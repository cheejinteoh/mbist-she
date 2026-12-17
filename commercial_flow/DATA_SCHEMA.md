# Commercial-flow datasets: schema (data not released)

The two commercial-flow datasets were produced with a licensed MBIST insertion flow (Tessent MemoryBIST through an
industrial wrapper) and Synopsys Design Compiler on the SAED32 educational library, from memory configurations of
industrial IP. They cannot be redistributed. The scripts in this folder run unchanged on any dataset with the
columns below. Place the files in `data/` or set `MBIST_DATA_DIR`.

## `mbist_area_dataset.csv` (4,470 rows; 4,451 after removing 19 rows below 10 um^2)

| Column | Type | Meaning |
|---|---|---|
| `No. of SRAM` | int | SRAM instances connected to MBIST |
| `No. of RF` | int | register-file instances connected to MBIST |
| `Total Memories` | int | all memory instances in the variant |
| `Excluded Memories` | int | instances excluded from MBIST |
| `No. of Clock Domains` | int | 1-3; one MBIST controller per clock domain |
| `Size of Address` | int | address depth of the memory family (words) |
| `Data Width` | int | word width (bits) |
| `MBIST Area` | float | cell area after insertion minus cell area before insertion (um^2), `report_area` |

A variant holds one memory type (SRAM or RF). Seven single-port families: 64-512 words, 8-32 bits.

## `mbist_testtime_dataset.csv` (624 rows)

| Column | Type | Meaning |
|---|---|---|
| `Row` | int | row addresses |
| `Column` | int | column addresses |
| `No. of Write Port` | int | 1-2 |
| `No. of Read Port` | int | 1-2 |
| `Test Cycle` | int | controller cycle count from the Tessent summary dictionary (13N March algorithm) |
| `clk1 (ns)`, `clk2 (ns)`, `clk3 (ns)` | float | functional clock periods of the three clock domains (5.3, 2.1, 3.4 ns) |
| `Test Time` | float | test time (ns) of the three controllers run one after another |

The cycle count follows `C = P (13 N + 36)` with `N = Row x Column` and `P` the number of port passes
(Section 4.2 of the article), which any user can verify on their own data.

## Port-role classifier

`ports.py` reads `verilog_signals.json`, a list of `{"code": <port name>, "label": <role>}` records taken from memory
RTL, and `macro_ports.json`, the list of port names declared in the memory macro's library view. Both come from the
same industrial IP and are not released; `results/ports.json` reports only scores and (true role, predicted role)
pairs, without port names. The open-flow counterpart (`open_flow/v3_extended_yosys071/port_liberty.py`) uses the public IHP SG13G2 SRAM Liberty views instead.

## Released results

`results/*.json` hold every aggregated number reported for the commercial flow (accuracies, fold scores, test
statistics, conformal coverage, design constants). Per-sample predictions are not included because they contain the
measured areas.
