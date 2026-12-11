# citelink

Citelink checks whether catalog records support the title, author, year, and institution printed in a citation. It extracts references from PDF text, parses Chinese thesis citations and English DOI citations, retrieves candidates, and keeps the supporting evidence for each field. Research commands also build synthetic composite citations, compare attribution methods, and estimate false-accusation rates.

The thesis dataset, original catalog captures, annotations, experimental outputs, and credentials are not included. Bundled reference fixtures are synthetic. Real institution names in the normalization table are public language vocabulary required by the frozen parser; their use in examples does not identify a real thesis.

## Differences from the thesis code

Based on the thesis code as frozen on 2026-11-06. Reference fixtures use invented titles, names, IDs, DOIs, journals, years, bibliographic coordinates, positions and support-map outputs; public institution names and public repository collection IDs are retained. The fixture-recording command, `ndltd acceptance`, `link acceptance`, live tests, real-data acceptance tests and their corpus fixtures were removed. Default data paths read `./data`; the annotation UI uses neutral citation-review wording; the optional CiteTracer checkout is resolved at `vendor/citetracer`; comments and help text omit private workspace, review-process and agent pointers. The JSONL reader preserves embedded Unicode line separators, matching the frozen code.

## Install

Python 3.11 or newer is required.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e . pytest
```

Installation requires access to dependencies or an existing local package cache. PDF extraction also requires the `pdftotext` executable (Poppler). The normal unit tests mock PDF extraction and service transports.

```sh
python3 -m pytest -q
python3 -m citelink --help
```

Annotation server tests require permission to bind a local socket. CiteTracer integration tests and OpenAI classifier tests skip unless the CiteTracer [upstream checkout](https://github.com/aaFrostnova/CiteTracer) exists at `vendor/citetracer`. The adapter expects upstream commit `0483831f017433b8361f2abf0567f075dd86ce70` and verifies it with git. This dependency is not bundled. The optional OpenAI classifier reads its credential from the environment; ordinary offline tests do not need one.

## Try a synthetic example

From the repository root, run:

```sh
python3 -m citelink parse file tests/fixtures/linker_v1_refs.jsonl
```

This writes parsed JSONL to standard output. Parsing needs no catalog access. Use `python3 -m citelink link --help`, `python3 -m citelink.h1a_cli --help`, and `python3 -m citelink.h2_cli --help` for the research commands.

The H1a workflow hashes the user’s own design note named `design-h1a.md` in `--g2b-dir`.

Local data defaults to `./data`. Set `CITELINK_DATA` to use another directory. For live collection, set `CITELINK_MAILTO` to your own contact address. No personal address is supplied. Adapter replay uses existing snapshot files and makes no requests; live/record operations contact the named public services.

## Data dictionary

Text files use UTF-8. JSONL contains one object per line. Identifiers in examples are invented; DOI-shaped strings are syntax examples and must not be treated as genuine publications. JSON object keys are case sensitive. Missing values usually use `null`; individual validators may require a field instead. Numbers under `year` in parsed citations use AD; NDLTD's academic-year field is interpreted as the two-year span `year + 1911` through `year + 1912`.

The following table describes the main pipeline's input and output formats. Examples show one record or a small object, omitting optional diagnostic metadata where indicated.

| File / direction | Fields and one synthetic example |
| --- | --- |
| `ndltd-csv/111ndltd.csv`, input | Nine CSV columns: `論文名稱(中文),論文名稱(外文),學校名稱,系所名稱,畢業學年度,學位類別,作者,指導教授,博碩士論文網址`. Row: `合成紙船研究,Synthetic boats,國立臺灣大學,資訊工程學系,111,碩士,王小明,李小華,https://example.test/11296/zz0001`. The legacy first header `論文名稱` is also accepted. |
| `ndltd-csv/manifest.json`, input/output | `fetched_at`, `files` with `year,path,http_status,bytes,sha256`: `{"fetched_at":"2026-01-01T00:00:00Z","files":[{"year":111,"path":"111ndltd.csv","http_status":200,"bytes":42,"sha256":"<digest>"}]}`. |
| `ndltd-index/ndltd.sqlite`, output/input | SQLite `records` columns: `record_id,title_zh,title_en,school,dept,year,degree,author,advisor,url,src_file,src_row` plus normalized `*_key` columns. Example record: `record_id=ndltd:zz0001,title_zh=合成紙船研究,author=王小明,year=111`. `titles_fts` indexes titles; `meta(k,v)` records normalization version, counts and input manifest. |
| `build-report.json`, output | `files`, `totals` contain import counters such as `rows_read,rows_inserted,rows_rejected`: `{"files":[],"totals":{"rows_read":1,"rows_inserted":1,"rows_rejected":0}}`. |
| `rejects.jsonl`, output | `file,row,reason,cells`: `{"file":"111ndltd.csv","row":2,"reason":"ncols!=9","cells":["bad example"]}`. |
| `crawl/manifest.jsonl`, output/input | Document metadata and download status, including `handle,collection,year,title,has_bitstream,pdf_path,sha256,fetched_at,http_status`: a synthetic manifest is in `tests/fixtures/composites_toy/crawl/manifest.jsonl`. Exact fields and a row are listed below. PDFs are binary inputs to extraction. |
| `extracted/ID.refs.jsonl`, output/input | `doc_id,idx,raw,class,script,lang_block,doi,year_hint,page_start,page_end,n_lines,start_ok`; minimal parser input: `{"doc_id":"example-1","idx":1,"raw":"王小明（2020）。合成紙船研究（未出版之碩士論文）。國立臺灣大學。","class":"zh_thesis"}`. |
| Parsed references, output/input | Original fields plus `authors,title,year,venue,source_type,parse_ok,parse_notes`, optionally `doi`: `{"authors":["王小明"],"title":"合成紙船研究","year":2020,"venue":"國立臺灣大學","source_type":"zh_thesis","parse_ok":true,"parse_notes":[]}`. |
| `ID.summary.json`, output/input | Document extraction counts/status and band counts. An exact synthetic example is listed below from `composites_toy/extracted`. |
| `snapshots/SOURCE/KEY.json`, output/input | Adapter envelope `source,op,query,status,http_status,records,error,retry_after_s,meta`, optional `body,headers,fetched_at`. Row: `{"source":"openalex","op":"search","query":{"title":"Synthetic boats","per_page":10},"status":"no_match","http_status":200,"records":[],"error":null,"retry_after_s":null,"meta":{}}`. `KEY` is the first 32 hex characters of SHA-256 of `source + "\u007c" + op + "\u007c" + canonical_query_json`. |
| Adapter record inside `records`, input/output | `source,record_id,title,authors,year,venue,doi,type,url,metadata_available,raw`: `{"source":"ncl","record_id":"ncl:9000000001","title":"合成紙船研究","authors":["王小明"],"year":2020,"venue":"國立臺灣大學","doi":null,"type":"thesis","url":null,"metadata_available":true,"raw":{"is_thesis":true}}`. |
| `runs/RUN/support.jsonl`, output/input | SupportMap: `cid,source_type,channels,elements,full_tuple,config,trail,pool_size,meta`. Element entries have `value,status,records`; evidence entries have `record_id,source,score`. Example fragment: `{"cid":"example-1#001","elements":{"title":{"value":"合成紙船研究","status":"supported","records":[{"record_id":"ndltd:zz0001","source":"ndltd","score":1.0}]}},"full_tuple":{"status":"witness","record_ids":["ndltd:zz0001"]}}`. |
| `runs/RUN/run.json`, output | Invocation metadata, input hashes, counts, and `run_id`: `{"run_id":"synthetic-run"}` is the identifier portion, not a complete run manifest. |
| `freeze.json`, input | Freeze metadata including `manifest_sha256,draw_seed`: `{"manifest_sha256":"<digest>","draw_seed":12345}`. |
| `ledger-ids.txt`, input | One exposed document ID per line: `example-1`. |
| `splits.json`, output/input | `schema,seed,freeze_manifest_sha256,n_cal_requested,definitions_version,counts,burn_record,dev,cal,test`. Partition entries contain document IDs and eligible citation indices; synthetic examples appear below. |
| `host-fields.json`, input | Host document field constraints; example below. |
| `fixture-h1a.json`, `fixture-h1a-edges.json`, input | Synthetic records, composites, expected rankings, validation cases; exact fields and one object are supplied in the files. These are executable test contracts, not experiment results. |
| `selections-TAG.jsonl`, output/input | Composite donor selection: `selection_id,host_doc_id,template,donors,works,values`; example values: `{"title":"合成紙船研究","author":"王小明","year":2020,"school":"國立臺灣大學","dept":"資訊工程學系","venue":"國立臺灣大學資訊工程學系"}`. |
| Render batches / responses, output/input | Batches contain `schema,batch_id,attempt,prompt_sha256,items`; response JSONL associates `selection_id` with `rendered`, for example `{"selection_id":"selection-1","rendered":"王小明（2020）。合成紙船研究〔未出版之碩士論文〕。國立臺灣大學。"}`. Render logs/records add acceptance and failure reasons. |
| `composites-TAG.jsonl`, output/input | Rendered composites with IDs, host, template, donor values and rendered citation; synthetic cases in `fixture-h1a.json` show the contract. |
| `items-SPLIT.jsonl`, output/input | Blinded `item_id,citation,records,pool`; example item: `{"item_id":"item-1","citation":{"title":"合成紙船研究","authors":["王小明"],"year":2020},"records":[],"pool":{"title":[],"author":[],"year":[],"venue":[]}}`. Gold/donor fields are rejected at the comparator input boundary. |
| `pools.json`, `gold.json`, `mask.json`, `components.json`, output/input | Item/element candidate ID lists; pool/native gold assignments; eligible `(composite_id,element)` pairs and primary units; connected components for resampling. Example pool fragment: `{"item-1":{"title":["ndltd:zz0001"]}}`; gold has `pool,native`; mask has `mask,primary`. |
| Attribution/comparator JSON, output/input | `schema,counts,rankings`, optionally `diagnostics,complete`; rankings map item → element → ordered IDs: `{"rankings":{"item-1":{"title":["ndltd:zz0001"]}},"counts":{}}`. |
| `queue/candidates.json`, output | Citation ID to candidate ID: `{"example-1#001":"ndltd:zz0001"}`. |
| `queue/queue.jsonl`, output/input | Annotation presentation records with citation and candidate fields, excluding system scores/verdicts. The annotation tests construct an exact synthetic queue. |
| `labels.jsonl` / `confirmations.jsonl`, input/output | Append-only annotation events: `case_id,doc_id,label,channels,minutes,record_ids,op_id` plus run/time/supersession fields. Example label fragment: `{"case_id":"example-1#001","doc_id":"example-1","label":"genuine","channels":["ndltd_web","ncl_web"],"minutes":1.0,"record_ids":["ndltd:zz0001"]}`. `final.json` is the reduced latest label state served by the annotation UI. |
| H2 `support.jsonl`, output | Linker support augmented with score and ordered verdict, including `cid,s,verdict`; example result fragment: `{"cid":"example-1#001","s":0.0,"verdict":"Passed"}`. |
| H2 `evidence-manifest.jsonl`, `residual-errors.jsonl`, output/input | Collected query references and failed attempts; keys include `kind,doc_id,idx,channel,op,query,status`. Example query fragment: `{"kind":"dev","doc_id":"example-1","idx":1,"channel":"ncl","op":"search","query":{"title":"合成紙船研究"},"status":"hit"}`. |
| Procedure / threshold / certificate JSON, output/input | Registered research records are versioned by `schema` and include hashes of inputs/code. Threshold records carry calibration mode, margin and threshold; certificate records carry cohort count, accusation count, bound and decision. These require the research workflow's complete inputs, not the abbreviated fragments in this table. |
| Custody `.tar`, registry JSON, `PACKAGE.json`, `UNSEALED.json`, output/input | A package's file-name/digest listing, package ID → registered digest, and opening marker. Example digest-map entry: `{"synthetic-package":"<digest>"}`. Exact package records are constructed and validated by `citelink/custody.py` and its tests. |
| `.sha256`, `CORPUS.sha256`, output/input | SHA-256 text digest, optionally followed by two spaces and filename: `<64 hexadecimal characters>  synthetic.json`. Hashes describe user-supplied files or synthetic examples, not the absent thesis corpus. |

Research commands create additional intermediate inventories, selection tallies, audit worksheets, filter decisions, validation markers, and descriptive tables. Their complete versioned schemas are enforced in the corresponding modules and demonstrated in the synthetic tests. Reproducing the thesis also requires its protocol and private inputs; this export does not substitute for those materials.

## Bundled fixture formats

The inventory below gives field names and one exact synthetic record for each fixture format used as a pipeline input or output. Deliberately malformed fixtures are identified explicitly. School names and fixed grammar tokens are retained so parser validation behaves as in the frozen implementation.

### `tests/fixtures/citations_w1.jsonl`

Fields: `authors`, `cid`, `doi`, `lang`, `raw`, `source_type`, `title`, `venue`, `year`. Large contract examples below show the first nested record.

```json
{
  "cid": "L1",
  "raw": "",
  "authors": [
    "王竹星"
  ],
  "title": "合成紙船觀測案例056研究",
  "year": 2024,
  "venue": "國立臺灣大學圖書資訊學系",
  "doi": null,
  "source_type": "zh_thesis",
  "lang": "zh"
}
```

### `tests/fixtures/citetracer_cases.json`

Fields: `classifier_response`, `different_response`, `mapped`, `pool_record`, `ranking_cases`, `schema`. Large contract examples below show the first nested record.

```json
{
  "ranking_cases": [
    {
      "name": "status",
      "element": "title",
      "pool": [
        "a",
        "z",
        "m"
      ],
      "comparisons": {
        "a": {
          "title": [
            "mismatch",
            1.0
          ],
          "author": "match",
          "year": "match",
          "venue": [
            "match",
            1.0
          ]
        },
        "z": {
          "title": [
            "candidate_missing",
            0.0
          ],
          "author": "mismatch",
          "year": "mismatch",
          "venue": [
            "mismatch",
            0.0
          ]
        },
        "m": {
          "title": [
            "match",
            0.0
          ],
          "author": "mismatch",
          "year": "mismatch",
          "venue": [
            "mismatch",
            0.0
          ]
        }
      },
      "expected": [
        "m",
        "z",
        "a"
      ]
    }
  ]
}
```

### `tests/fixtures/composites_toy/crawl/manifest.jsonl`

Fields: `collection`, `handle`, `has_bitstream`, `year`. The toy manifest carries a subset of the fields listed in the data dictionary above. Large contract examples below show the first nested record.

```json
{
  "handle": "4001",
  "collection": "123456789/5",
  "year": 2020,
  "has_bitstream": true
}
```

### `tests/fixtures/composites_toy/extracted/4001.refs.jsonl`

Fields: `class`, `doc_id`, `doi`, `idx`, `script`. Large contract examples below show the first nested record.

```json
{
  "doc_id": "4001",
  "idx": 0,
  "class": "zh_thesis",
  "script": "cjk",
  "doi": null
}
```

### `tests/fixtures/composites_toy/extracted/4001.summary.json`

Fields: `doc_id`, `n`. Large contract examples below show the first nested record.

```json
{
  "doc_id": "4001",
  "n": 11
}
```

### `tests/fixtures/composites_toy/extracted/_batch_summary.json`

Fields: `note`. Large contract examples below show the first nested record.

```json
{
  "note": "batch summary, ignored"
}
```

### `tests/fixtures/composites_toy/host-fields.json`

Fields: `105`, `5`. Large contract examples below show the first nested record.

```json
{
  "5": [
    "圖書",
    "資訊學",
    "檔案"
  ],
  "105": [
    "社會"
  ]
}
```

### `tests/fixtures/composites_toy/splits.json`

Fields: `cal`, `dev`, `schema`, `test`. Large contract examples below show the first nested record.

```json
{
  "schema": "citelink.splits/1",
  "dev": [
    {
      "doc_id": "7001"
    }
  ],
  "cal": [
    {
      "doc_id": "7002",
      "citations": [
        1
      ]
    }
  ],
  "test": [
    {
      "doc_id": "7003",
      "idx": 1,
      "band": "index"
    }
  ]
}
```

### `tests/fixtures/fixture-h1a-edges.json`

Fields: `composites`, `entity_resolution`, `expected`, `filter_cases`, `p9_cases`, `purpose`, `records_ncl`, `records_ndltd`, `retriever_cases`, `reuse_check`, `schema`. Large contract examples below show the first nested record.

```json
{
  "records_ndltd": [
    {
      "record_id": "ndltd:e01",
      "title_zh": "圖書服務",
      "title_zh_key": "图书服务",
      "author": "王小明",
      "author_key": "王小明",
      "year": 104,
      "school": "國立臺灣大學",
      "school_key": "国立台湾大学",
      "dept": "圖書資訊學系",
      "dept_key": "图书资讯学系",
      "degree": "碩士"
    }
  ]
}
```

### `tests/fixtures/fixture-h1a.json`

Fields: `composites`, `date_inadmissible_example`, `expected`, `expected_diffs`, `hosts`, `members`, `params`, `purpose`, `records_ndltd`, `rejected_selections`, `schema`, `work_of`. Large contract examples below show the first nested record.

```json
{
  "records_ndltd": [
    {
      "record_id": "ndltd:p01",
      "title_zh": "圖書服務",
      "title_zh_key": "图书服务",
      "author": "王小明",
      "author_key": "王小明",
      "year": 104,
      "school": "國立臺灣大學",
      "school_key": "国立台湾大学",
      "dept": "圖書資訊學系",
      "dept_key": "图书资讯学系",
      "degree": "碩士"
    }
  ]
}
```

### `tests/fixtures/fixture-h2.json`

Fields: `harness_cases`, `linker_config`, `purpose`, `schema`, `score_cases`, `table_cases`, `threshold_cases`, `verdict_classes`. Large contract examples below show the first nested record.

```json
{
  "score_cases": [
    {
      "id": "S01_passed_precedence",
      "note": "r1 supports title, author and year; two junk records would form a title/author split. Passed wins by row order; s(c) is 0 anyway because r1 is in both the title set and the author set.",
      "parse_ok": true,
      "support_map": {
        "channels": {
          "ndltd": "hit",
          "ncl": "hit"
        },
        "full_tuple": {
          "status": "witness"
        },
        "elements": {
          "title": {
            "value": "虛構紙橋示例海鎮觀光之研究",
            "records": [
              {
                "record_id": "ndltd:aaaa01",
                "source": "ndltd",
                "score": 1.0
              },
              {
                "record_id": "ndltd:aaaa02",
                "source": "ndltd",
                "score": 0.9
              }
            ]
          },
          "author": {
            "value": "王小明",
            "records": [
              {
                "record_id": "ndltd:aaaa01",
                "source": "ndltd",
                "score": 1.0
              },
              {
                "record_id": "ncl:900001",
                "source": "ncl",
                "score": 1.0
              }
            ]
          },
          "year": {
            "value": 2016,
            "records": [
              {
                "record_id": "ndltd:aaaa01",
                "source": "ndltd",
                "score": 1.0
              }
            ]
          },
          "venue": {
            "value": "國立臺灣大學地理環境資源學系",
            "records": []
          }
        }
      },
      "t": 0.0,
      "expected": {
        "passed": true,
        "best1": 3,
        "split": false,
        "s": 0.0,
        "verdict": "Passed",
        "class": "passed"
      }
    }
  ]
}
```

### `tests/fixtures/h2_collect_toy/extracted/c1.refs.jsonl`

Fields: `class`, `doc_id`, `doi`, `idx`, `raw`. Large contract examples below show the first nested record.

```json
{
  "doc_id": "c1",
  "idx": 1,
  "class": "zh_thesis",
  "doi": null,
  "raw": "林小華（2008）。《測試題名甲之研究》。國立清華大學資訊工程學系碩士論文。"
}
```

### `tests/fixtures/h2_collect_toy/payloads/doiorg_csl.json`

Fields: `DOI`, `author`, `container-title`, `issued`, `title`, `type`. Large contract examples below show the first nested record.

```json
{
  "DOI": "10.1234/toy.2015.001",
  "type": "article-journal",
  "title": "An invented toy title for testing",
  "author": [
    {
      "family": "Doe",
      "given": "J."
    },
    {
      "family": "Roe",
      "given": "R."
    }
  ],
  "issued": {
    "date-parts": [
      [
        2015
      ]
    ]
  },
  "container-title": "Journal of Toy Studies"
}
```

### `tests/fixtures/h2_collect_toy/payloads/openalex_search.json`

Fields: `meta`, `results`. Large contract examples below show the first nested record.

```json
{
  "meta": {
    "count": 1
  },
  "results": [
    {
      "id": "https://openalex.org/W0000000001",
      "doi": "https://doi.org/10.1234/toy.2015.001",
      "display_name": "An invented toy title for testing",
      "publication_year": 2015,
      "type": "article",
      "authorships": [
        {
          "author": {
            "display_name": "J. Doe"
          }
        },
        {
          "author": {
            "display_name": "R. Roe"
          }
        }
      ],
      "primary_location": {
        "source": {
          "display_name": "Journal of Toy Studies"
        }
      },
      "ids": {
        "doi": "https://doi.org/10.1234/toy.2015.001"
      }
    }
  ]
}
```

### `tests/fixtures/h2_collect_toy/payloads/openalex_work.json`

Fields: `authorships`, `display_name`, `doi`, `id`, `ids`, `primary_location`, `publication_year`, `type`. Large contract examples below show the first nested record.

```json
{
  "id": "https://openalex.org/W0000000001",
  "doi": "https://doi.org/10.1234/toy.2015.001",
  "display_name": "An invented toy title for testing",
  "publication_year": 2015,
  "type": "article",
  "authorships": [
    {
      "author": {
        "display_name": "J. Doe"
      }
    },
    {
      "author": {
        "display_name": "R. Roe"
      }
    }
  ],
  "primary_location": {
    "source": {
      "display_name": "Journal of Toy Studies"
    }
  },
  "ids": {
    "doi": "https://doi.org/10.1234/toy.2015.001"
  }
}
```

### `tests/fixtures/h2_collect_toy/splits.json`

Fields: `cal`, `dev`, `schema`, `seed`, `test`. Large contract examples below show the first nested record.

```json
{
  "schema": "citelink.splits/1",
  "seed": 1,
  "dev": [
    {
      "doc_id": "d1",
      "reasons": [
        "sample"
      ]
    }
  ],
  "cal": [
    {
      "doc_id": "c1",
      "citations": [
        1,
        2,
        3
      ]
    }
  ],
  "test": [
    {
      "doc_id": "t1",
      "idx": 1,
      "band": "index"
    }
  ]
}
```

### `tests/fixtures/h2_procedure_toy/dev-composites.json`

Fields: `composite_id`, `rendered`. Large contract examples below show the first nested record.

```json
{
  "composite_id": "cmp:d01:1",
  "rendered": "測試丑（2022）。《虛構紙橋模型的色彩排序方法研究》。國立政治大學圖書資訊與檔案學研究所碩士論文。"
}
```

### `tests/fixtures/linker_expect.json`

Fields: `L1`, `L2`, `L3`, `L4`, `L5`, `L6`, `L7`, `L8`, `L9`. Large contract examples below show the first nested record.

```json
{
  "L1": {
    "channels.nbinet": "not_configured",
    "channels.ndltd": "hit",
    "elements.author.status": "supported",
    "elements.title.records.0.record_id": "ndltd:9000000101",
    "elements.title.status": "supported",
    "elements.venue.status": "supported",
    "elements.year.status": "supported",
    "full_tuple.record_ids": [
      "ndltd:9000000101"
    ],
    "full_tuple.status": "witness"
  },
  "L2": {
    "elements.author.records.0.record_id": "ndltd:9000000104",
    "elements.author.status": "supported",
    "elements.title.records.0.record_id": "ndltd:9000000109",
    "elements.title.status": "supported",
    "elements.year.status": "supported",
    "full_tuple.status": "no_witness"
  },
  "L3": {
    "elements.author.status": "supported",
    "elements.title.status": "unattested",
    "full_tuple.status": "no_witness"
  },
  "L4": {
    "elements.title.records.0.record_id": "ndltd:9000000104",
    "elements.title.status": "supported",
    "full_tuple.record_ids": [
      "ndltd:9000000104"
    ],
    "full_tuple.status": "witness"
  }
}
```

### `tests/fixtures/linker_no_witness_16.jsonl`

Fields: `cause`, `citation`, `expected`, `records`. Large contract examples below show the first nested record.

```json
{
  "cause": "non_taiwan",
  "citation": {
    "cid": "synthetic-ref-177#7177",
    "authors": [
      "王雲新"
    ],
    "title": "合成紙船觀測案例167研究",
    "year": 2024,
    "venue": "南京模型大學紙船松林學院課程與教學專業",
    "source_type": "zh_thesis",
    "lang": "zh"
  },
  "records": [],
  "expected": "out_of_frame"
}
```

### `tests/fixtures/linker_v1_refs.jsonl`

Fields: `class`, `doc_id`, `doi`, `idx`, `raw`, `script`, `year_hint`. Large contract examples below show the first nested record.

```json
{
  "doc_id": "fixture-doc",
  "idx": 1,
  "raw": "王遠禾（2005）。合成紙船觀測案例104研究［未出版之碩士論文］。國立臺灣大學圖書資訊學研究所。",
  "class": "zh_thesis",
  "script": "cjk",
  "doi": null,
  "year_hint": 2005
}
```

### `tests/fixtures/ndltd_mini.csv`

Fields: `作者`, `博碩士論文網址`, `學位類別`, `學校名稱`, `指導教授`, `畢業學年度`, `系所名稱`, `論文名稱(中文)`, `論文名稱(外文)`. Large contract examples below show the first nested record.

```json
{
  "論文名稱(中文)": "虛構紙橋模型的色彩排序方法研究",
  "論文名稱(外文)": "Taiwan Citizen Science Data",
  "學校名稱": "國立臺灣大學",
  "系所名稱": "圖書資訊學系",
  "畢業學年度": "111",
  "學位類別": "碩士",
  "作者": "測試甲",
  "指導教授": "指導甲甲",
  "博碩士論文網址": "https://hdl.handle.net/11296/tw0001"
}
```

### `tests/fixtures/parse_grammar45.jsonl`

Fields: `cid`, `class`, `expected`, `raw`. Large contract examples below show the first nested record.

```json
{
  "cid": "synthetic-ref-081#7081",
  "raw": "王雲和（2018）。合成紙船觀測案例024研究。未出版之碩士論文，淡江大學紙船晴平學系，宜蘭市。",
  "class": "zh_thesis",
  "expected": {
    "authors": [
      "王雲和"
    ],
    "title": "合成紙船觀測案例024研究",
    "year": 2018,
    "venue": "淡江大學紙船晴平學系"
  }
}
```

### `tests/fixtures/parse_zh_thesis_v2.jsonl`

Fields: `authors`, `doc_id`, `expect_ok`, `idx`, `raw`, `title`, `v1_ok`, `venue`, `year`. Large contract examples below show the first nested record.

```json
{
  "doc_id": "synthetic-ref-001",
  "idx": 7001,
  "raw": "王青安（2016）。合成紙船觀測案例198研究。未出版碩士論文，宜蘭市：國立中山大學。",
  "v1_ok": false,
  "expect_ok": true,
  "authors": [
    "王青安"
  ],
  "title": "合成紙船觀測案例198研究",
  "year": 2016,
  "venue": "國立中山大學"
}
```

### `tests/fixtures/render_cases.json`

Fields: `cases`, `note`, `schema`. Large contract examples below show the first nested record.

```json
{
  "cases": [
    {
      "case_id": "exact",
      "values": {
        "title": "圖書服務",
        "author": "李大華",
        "year": 2016,
        "school": "國立政治大學",
        "dept": "社會學系",
        "venue": "國立政治大學社會學系"
      },
      "rendered": "李大華（2016）。圖書服務〔未出版之碩士論文〕。國立政治大學社會學系。",
      "expect_ok": true,
      "expect_reason": null,
      "expect_retry_useless": false
    }
  ]
}
```
