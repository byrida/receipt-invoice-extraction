# Receipt and invoice field extraction: OCR vs zero-shot VLM vs LoRA VLM

Extract three fields (**merchant, date, total**) from receipt and invoice photos, including Arabic-English receipts.
We compare **OCR + rules** (EasyOCR, PaddleOCR), a **zero-shot VLM** (Qwen2.5-VL-3B-Instruct) and a **LoRA fine-tuned VLM**,
on three public datasets, and measure accuracy and cost.

University research project. Authors: Rida Mudassar, Fatima Umar, Maham Rizwan.

## Research questions
1. **RQ1** Which method is best, and at what cost?
2. **RQ2** How much worse are the methods on Arabic / mixed Arabic-English receipts than on English ones?
3. **RQ3** On unseen invoice layouts, does LoRA still help, or does it only memorise templates?
4. **RQ4** Does a LoRA trained on receipts transfer to invoices (and the other way round)?

## Data (not included in this repo, download it yourself)
| Dataset | Used for | Where |
|---|---|---|
| ReceiptSense / CORU (Arabic-English receipts) | RQ1, RQ2 | Hugging Face `abdoelsayed/CORU`, file `QA/test.zip` |
| FATURA (English invoices, 50 layouts) | RQ3, RQ4 | Zenodo record 10371464 (`FATURA2.zip`) |
| SROIE (English-only receipts) | RQ2 control | GitHub `zzzDavid/ICDAR-2019-SROIE` |

Splits: ReceiptSense 387 receipts → 270 train / 39 val / 78 test (seed 42, `results/receiptsense/splits.csv`).
FATURA uses the dataset's own layout split (40 seen / 10 unseen layouts); 120 training invoices (3 per layout), 80 unseen-layout test, 80 seen-layout test, 20 dev (`results/fatura/fatura_splits.csv`).
SROIE: 80 random receipts (`results/sroie/sroie_test80.csv`).

## Main results (95% Wilson intervals are in the notebook outputs; tests in `results/stats/`)

### RQ1: ReceiptSense, 78 test receipts
| Method | Merchant strict | Merchant lenient | Date | Total |
|---|---|---|---|---|
| EasyOCR (English) + rules | 40% | 53% | 76% | 68% |
| EasyOCR (Arabic+English) + rules | 14% | 23% | 49% | 56% |
| PaddleOCR + rules | 26% | 36% | 76% | 85% |
| Zero-shot Qwen2.5-VL-3B | 87% | 96% | 95% | 91% |
| LoRA Qwen2.5-VL-3B (1 epoch) | 91% | 96% | 99% | 92% |

The VLM is far better than OCR on merchant and date. LoRA over zero-shot is a small, **not significant** gain (best case 3 wins vs 0, p = 0.25). PaddleOCR is competitive on totals (p = 0.27 vs zero-shot).

### Cost
| Method | Cost |
|---|---|
| EasyOCR | about 1.6 s per receipt |
| PaddleOCR (CPU) | about 5.5 s per image |
| Zero-shot (fp32, 2x T4; fp16 gave garbage output) | 8.8 s per receipt, 9.6 + 8.1 GB GPU memory |
| LoRA on receipts (r=8, 3.7M trainable parameters, 1 epoch, 270 receipts) | 83 min training, 13.4 + 7.7 GB, 9.1 s per receipt |
| LoRA on FATURA (120 invoices) | 15 min training, 10.9 + 7.0 GB, 5.2 s per invoice |

### RQ2: Arabic share (lenient merchant / date / total)
| Method | English-only (SROIE) | ReceiptSense, least Arabic | ReceiptSense, most Arabic |
|---|---|---|---|
| Zero-shot | 95 / 100 / 99% | 100 / 95 / 98% | 88 / 97 / 90% |
| LoRA | 96 / 99 / 96% | 100 / 100 / 97% | 88 / 98 / 93% |
| EasyOCR | 35 / 78 / 49% | 66 / 88 / 79% | 29 / 59 / 63% |

(ReceiptSense groups = below / above the median Arabic share, validation + test pooled, n = 58 vs 59.)
OCR drops clearly with more Arabic (EasyOCR merchant p = 0.0001, date p = 0.0007). The VLM drops little: zero-shot merchant p = 0.013, which does not survive correction for the 9 tests run.
OCR is also weak on English-only SROIE, so its weakness is not only about Arabic.

### RQ3: FATURA merchant (date and total are about 100% for both)
| | Zero-shot | LoRA |
|---|---|---|
| Unseen layouts | 97% | 75% |
| Seen layouts | 90% | 84% |

LoRA does not help. It learned the dataset's "leave merchant empty when only a logo is printed" habit and over-used it on new layouts. The loss comes from **3 of the 9 labelled unseen layouts** (12, 50, 25).

### RQ4: transfer
No adapter beats zero-shot on the other domain (receipt LoRA on unseen invoices: merchant 90% vs 97%; invoice LoRA on receipts: strict merchant 79% vs 87%, lenient 96% for both).

## Repository layout
```
code/receipt_invoice_extraction_full.ipynb   the whole pipeline in run order, 59 cells (outputs cleared)
results/receiptsense/                splits, OCR + zero-shot + LoRA predictions, EasyOCR raw output, orientation log
results/fatura/                      splits and zero-shot / LoRA predictions
results/sroie/                       the 80 receipts, predictions of all methods, raw OCR
results/cross_transfer/              RQ4 predictions
results/stats/                       paired sign tests, Arabic-share Fisher tests
adapters/lora_receipts/              LoRA adapter trained on 270 receipts (about 15 MB)
adapters/lora_fatura/                LoRA adapter trained on 120 invoices (about 15 MB)
```
Load an adapter: `PeftModel.from_pretrained(base_model, "adapters/lora_receipts")` with `Qwen/Qwen2.5-VL-3B-Instruct` as the base model.

## How to reproduce
1. Kaggle notebook with 2x T4 GPU and Internet on; store your Hugging Face token in Kaggle Secrets under the name `HF_TOKEN` (never write the token into a cell).
2. Download the three datasets (table above).
3. Run `code/receipt_invoice_extraction_full.ipynb` top to bottom in one session. Order: data and orientation, EasyOCR + rules, zero-shot VLM, receipt LoRA, FATURA, cross-transfer, SROIE, reading-recall check, PaddleOCR, statistical tests. Cells 51 and 52 are two failed PaddleOCR install attempts (kept for the record); cells 53 and 54 are the working install (separate Python 3.11 environment made with `uv`, run on CPU).
4. The prompts are fixed in the code and were frozen before the test sets were used; the test sets were used once.

## Process notes (stated openly)
- The lenient merchant rule (one name contained in the other) was designed after looking at validation errors; it is applied to all methods.
- The FATURA date scorer was widened to years 1900–2035 after the first zero-shot test run (old dates were marked wrong). Only the scorer changed, for all methods; no model was re-run and the prompt was not touched.
- OCR rules were tuned lightly on 39 validation receipts, then frozen, and also used unchanged for PaddleOCR and for SROIE.
- About 44% of ReceiptSense photos were sideways; all were auto-rotated before any method ran.

## Limitations
- Small test sets (78, 80, 80), so intervals are wide. Items from the same shop or layout are not independent, so intervals and p-values are slightly optimistic.
- Many statistical tests were run; only small p-values are treated as evidence.
- Zero-shot is near the ceiling, so LoRA has little room. One LoRA run per setting (no seed variation), one model size (3B).
- OCR rules were written for EasyOCR on Egyptian receipts; PaddleOCR was run in English mode on CPU.
- The Arabic share comes from noisy OCR and the Arabic groups are partly different shops: results are "consistent with an Arabic effect", not proof. SROIE is Malaysian scans and repeats shops.
- Merchant gold labels are inconsistent (sometimes a person or a place); FATURA often prints only a logo. FATURA is synthetic and English-only. Only three fields were tested.

## Licences, attribution and data
**Code:** add a `LICENSE` file of your choice (MIT is common).

**Datasets are not redistributed. Please credit them if you reuse this work:**
| Dataset | Licence (checked 28 Nov 2026) | What is in this repo |
|---|---|---|
| ReceiptSense / CORU | Hugging Face licence tag says CC BY 4.0; the dataset card text says MIT. Both allow reuse with credit. Paper: arXiv 2406.04493. | Our splits and the merchant / date / total labels for 387 receipts (`splits.csv`, `qa_fields.csv`), with credit |
| FATURA | CC BY 4.0 (Zenodo record 10371464). Paper: arXiv 2311.11856. | Our splits and the SELLER_NAME / DATE / TOTAL text for the 440 invoices we sampled, with credit |
| SROIE (ICDAR 2019) | No data licence is stated (the GitHub repo's MIT licence covers its code). Paper: arXiv 2103.10213. | **No labels.** Only the file numbers of our 80 receipts (`sroie_test80.csv`) and model predictions. To rebuild the subset: sort the 626 files in the dataset's `key/` folder and take `DataFrame.sample(80, random_state=42)`. |

Images are never included. The images may contain personal data, and ReceiptSense says its release has PII-redacted versions; we did not copy any images.
