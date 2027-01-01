# External Third-Party Sample Invoices (`data/external_invoices/`)

All PDFs/scans in this folder are unmodified third-party sample documents (or lossless PDF wrappers of original scanned receipt/invoice images) downloaded from public GitHub repositories so `parse_invoice_pdf_bytes` can be benchmarked outside Proviso-authored templates.

| File | Origin | Layout Type |
| :--- | :--- | :--- |
| `azure_sample_invoice.pdf` | `https://raw.githubusercontent.com/ssukhpinder/AzureOpenAI/main/samples/Azure.OpenAI.DocumentIntelligence/sample-document/sample-invoice.pdf` | Commercial multi-column invoice (`$100` subtotal + `$10` tax + `$500` prior balance = `$610`) |
| `excid3_receipts_invoice.pdf` | `https://raw.githubusercontent.com/excid3/receipts/master/examples/invoice.pdf` | Clean SaaS subscription invoice (`<desc> <unit_cost> <qty> <amount>`) |
| `gautam_ORDER_*.pdf` (4 files) | `https://github.com/gautam132002/invoice-pdf-data-extraction/tree/main/inp_pdf` | Multi-page wholesale apparel order matrix with EUR unit prices and size grids |
| `invoicenet_scan_1.pdf` | `https://github.com/RijunLiao/InvoiceNet` (`1.jpg` wrapped cleanly via PyMuPDF) | Scanned camera/receipt image (0 embedded text; requires CPU OCR) |
