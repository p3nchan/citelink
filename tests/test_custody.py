import io
import json
import os
import tarfile
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from citelink.custody import REQUIRED_CHECKS, CustodyError, register, seal, sha256_file, unseal

PACKAGE = "h1a-test-v1"


class CustodyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base = self.root / "source"
        self.base.mkdir()
        (self.base / "b.txt").write_text("bravo\n", encoding="utf-8")
        (self.base / "a.txt").write_text("alpha\n", encoding="utf-8")
        self.files = [self.base / "b.txt", self.base / "a.txt"]
        self.checks = self.root / "checks.json"
        self.check_values = dict.fromkeys(REQUIRED_CHECKS, True)
        self.checks.write_text(json.dumps(self.check_values), encoding="utf-8")
        self.registry = self.root / "registry.json"

    def seal_and_register(self, archive, files=None, package_id=PACKAGE):
        digest = seal(self.files if files is None else files, self.base, archive, package_id)
        register(self.registry, package_id, digest)
        return digest

    def test_seal_is_deterministic_across_time_and_input_order(self):
        first = self.root / "first.tar"
        second = self.root / "second.tar"
        first_hash = seal(self.files, self.base, first, PACKAGE)
        second_hash = seal(list(reversed(self.files)), self.base, second, PACKAGE)
        self.assertEqual(first_hash, second_hash)
        self.assertEqual(first.read_bytes(), second.read_bytes())

        os.utime(self.base / "a.txt", (2_000_000_000, 2_000_000_000))
        third = self.root / "third.tar"
        self.assertEqual(seal(self.files, self.base, third, PACKAGE), first_hash)
        with tarfile.open(first, "r:") as archive:
            self.assertEqual(archive.getnames(), ["PACKAGE.json", "a.txt", "b.txt"])
            package = json.load(archive.extractfile("PACKAGE.json"))
        self.assertEqual(package, {"package_id": PACKAGE, "files": ["a.txt", "b.txt"]})

    def test_register_refuses_to_replace_an_existing_package(self):
        archive = self.root / "sealed.tar"
        digest = seal(self.files, self.base, archive, PACKAGE)
        register(self.registry, PACKAGE, digest)
        with self.assertRaises(CustodyError):
            register(self.registry, PACKAGE, "0" * 64)
        self.assertEqual(json.loads(self.registry.read_text(encoding="utf-8")), {PACKAGE: digest})

    def test_unseal_succeeds_once_and_records_custody(self):
        archive = self.root / "sealed.tar"
        digest = self.seal_and_register(archive)
        destination = self.root / "opened"
        self.assertEqual(unseal(archive, self.registry, PACKAGE, destination, self.checks), destination)
        self.assertEqual((destination / "a.txt").read_text(encoding="utf-8"), "alpha\n")
        record = json.loads((destination / "UNSEALED.json").read_text(encoding="utf-8"))
        self.assertEqual(record["sha256"], digest)
        self.assertEqual(record["abort_checks"], self.check_values)
        self.assertEqual(record["package_id"], PACKAGE)
        self.assertEqual(record["state"], "opened")
        self.assertIn("+00:00", record["opened_at"])
        archive_record = json.loads(Path(str(archive) + ".unsealed.json").read_text(encoding="utf-8"))
        self.assertEqual(archive_record["package_id"], PACKAGE)
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, destination, self.checks)

    def test_same_archive_cannot_be_unsealed_to_a_fresh_destination(self):
        archive = self.root / "sealed.tar"
        self.seal_and_register(archive)
        unseal(archive, self.registry, PACKAGE, self.root / "opened-a", self.checks)

        destination_b = self.root / "opened-b"
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, destination_b, self.checks)
        self.assertTrue(not destination_b.exists() or not any(destination_b.iterdir()))

    def test_different_packages_cannot_use_the_same_destination(self):
        first_archive = self.root / "first.tar"
        self.seal_and_register(first_archive)
        second_package = "h2-genuine-v1"
        second_archive = self.root / "second.tar"
        (self.base / "a.txt").write_text("replacement\n", encoding="utf-8")
        self.seal_and_register(second_archive, [self.base / "a.txt"], second_package)

        destination = self.root / "opened"
        unseal(first_archive, self.registry, PACKAGE, destination, self.checks)
        original_files = {
            path.relative_to(destination): path.read_bytes()
            for path in destination.rglob("*")
            if path.is_file()
        }

        with self.assertRaisesRegex(CustodyError, "^destination already exists: "):
            unseal(second_archive, self.registry, second_package, destination, self.checks)
        self.assertEqual({
            path.relative_to(destination): path.read_bytes()
            for path in destination.rglob("*")
            if path.is_file()
        }, original_files)
        self.assertFalse(Path(str(second_archive) + ".unsealed.json").exists())

    def test_preexisting_empty_destination_is_rejected(self):
        archive = self.root / "sealed.tar"
        self.seal_and_register(archive)
        destination = self.root / "already-there"
        destination.mkdir()

        with self.assertRaisesRegex(CustodyError, "^destination already exists: "):
            unseal(archive, self.registry, PACKAGE, destination, self.checks)
        self.assertEqual(list(destination.iterdir()), [])
        self.assertFalse(Path(str(archive) + ".unsealed.json").exists())

    def test_symlink_destination_is_rejected(self):
        archive = self.root / "sealed.tar"
        self.seal_and_register(archive)
        destination = self.root / "linked-destination"
        destination.symlink_to(self.root / "missing-target", target_is_directory=True)

        with self.assertRaisesRegex(CustodyError, "^destination already exists: "):
            unseal(archive, self.registry, PACKAGE, destination, self.checks)
        self.assertTrue(destination.is_symlink())
        self.assertFalse(Path(str(archive) + ".unsealed.json").exists())

    def test_wrong_hash_raises(self):
        archive = self.root / "sealed.tar"
        seal(self.files, self.base, archive, PACKAGE)
        register(self.registry, PACKAGE, "0" * 64)
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, self.root / "opened", self.checks)

    def test_missing_or_failed_abort_checks_raise(self):
        archive = self.root / "sealed.tar"
        self.seal_and_register(archive)
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, self.root / "missing-dest", self.root / "absent.json")

        failed = self.root / "failed.json"
        failed.write_text(json.dumps({**self.check_values, "retries_exhausted": False}), encoding="utf-8")
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, self.root / "failed-dest", failed)
        self.assertFalse((self.root / "failed-dest").exists())

    def test_missing_checks_and_invalid_package_ids_raise(self):
        archive = self.root / "sealed.tar"
        self.seal_and_register(archive)
        cases = {
            "unnamed": {"ok": True},
            "missing-check": {name: True for name in REQUIRED_CHECKS[:-1]},
        }
        for name, payload in cases.items():
            with self.subTest(case=name):
                checks = self.root / f"{name}.json"
                checks.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(CustodyError):
                    unseal(archive, self.registry, PACKAGE, self.root / f"{name}-dest", checks)
                self.assertFalse((self.root / f"{name}-dest").exists())
        for bad_id in ("", "H1A-test", "-h1a", "a" * 65, "h1a/test", "h1a-test-v1\n"):
            with self.subTest(package_id=bad_id), self.assertRaises(CustodyError):
                unseal(archive, self.registry, bad_id, self.root / "bad-id-dest", self.checks)

        extra_true = self.root / "extra-true.json"
        extra_true.write_text(json.dumps({**self.check_values, "package_id": "ignored"}), encoding="utf-8")
        self.assertEqual(unseal(archive, self.registry, PACKAGE, self.root / "extra-dest", extra_true), self.root / "extra-dest")

    def test_separate_packages_have_separate_markers(self):
        h1a = self.root / "h1a.tar"
        h1a_digest = seal(self.files, self.base, h1a, PACKAGE)
        register(self.registry, PACKAGE, h1a_digest)
        h2 = self.root / "h2.tar"
        h2_digest = seal([self.base / "a.txt"], self.base, h2, "h2-genuine-v1")
        register(self.registry, "h2-genuine-v1", h2_digest)
        h2_checks = self.root / "h2-checks.json"
        h2_checks.write_text(json.dumps(self.check_values), encoding="utf-8")

        unseal(h1a, self.registry, PACKAGE, self.root / "opened-h1a", self.checks)
        unseal(h2, self.registry, "h2-genuine-v1", self.root / "opened-h2", h2_checks)
        record = json.loads((self.root / "opened-h2" / "UNSEALED.json").read_text(encoding="utf-8"))
        self.assertEqual(record["package_id"], "h2-genuine-v1")
        with self.assertRaises(CustodyError):
            unseal(h2, self.registry, "h2-genuine-v1", self.root / "opened-h2-again", h2_checks)

    def test_wrong_package_id_is_rejected_before_destination_is_written(self):
        archive = self.root / "h2.tar"
        digest = seal(self.files, self.base, archive, "h2-genuine-v1")
        register(self.registry, PACKAGE, digest)
        destination = self.root / "wrong-package"
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, destination, self.checks)
        self.assertFalse(destination.exists())
        self.assertFalse(Path(str(archive) + ".unsealed.json").exists())

    def test_failed_extraction_leaves_opening_record_and_retry_refuses(self):
        archive = self.root / "sealed.tar"
        digest = self.seal_and_register(archive)
        original_extractfile = tarfile.TarFile.extractfile

        def fail_on_payload(open_archive, member):
            if member.name == "PACKAGE.json":
                return original_extractfile(open_archive, member)
            raise OSError("simulated extraction failure")

        with mock.patch.object(tarfile.TarFile, "extractfile", fail_on_payload):
            with self.assertRaises(CustodyError):
                unseal(archive, self.registry, PACKAGE, self.root / "failed-open", self.checks)
        opening = json.loads(Path(str(archive) + ".unsealed.json").read_text(encoding="utf-8"))
        self.assertEqual(opening, {
            "state": "opening", "package_id": PACKAGE, "sha256": digest,
            "started_at": opening["started_at"],
        })
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, self.root / "retry", self.checks)

    def test_two_threads_racing_allow_exactly_one_open(self):
        archive = self.root / "sealed.tar"
        self.seal_and_register(archive)
        barrier = threading.Barrier(2)

        def attempt(name):
            barrier.wait()
            try:
                unseal(archive, self.registry, PACKAGE, self.root / name, self.checks)
                return "opened"
            except CustodyError:
                return "refused"

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(attempt, ("thread-a", "thread-b")))
        self.assertEqual(sorted(results), ["opened", "refused"])

    def test_parent_traversal_is_rejected_before_extraction(self):
        archive = self.root / "malicious.tar"
        payload = b"escape"
        with tarfile.open(archive, "w") as built:
            manifest = json.dumps({"package_id": PACKAGE, "files": ["../evil.txt"]}).encode()
            package_info = tarfile.TarInfo("PACKAGE.json")
            package_info.size = len(manifest)
            built.addfile(package_info, io.BytesIO(manifest))
            info = tarfile.TarInfo("../evil.txt")
            info.size = len(payload)
            built.addfile(info, io.BytesIO(payload))
        register(self.registry, PACKAGE, sha256_file(archive))
        destination = self.root / "opened"
        with self.assertRaises(CustodyError):
            unseal(archive, self.registry, PACKAGE, destination, self.checks)
        self.assertFalse((self.root / "evil.txt").exists())
        self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
