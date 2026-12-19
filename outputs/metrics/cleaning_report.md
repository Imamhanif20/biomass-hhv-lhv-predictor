# Laporan Pembersihan Data & Validasi Neraca Massa Biomassa (Tahap 1)

## Ringkasan Alur Data
- **Jumlah baris awal (`biomass_raw.csv`)**: 315 baris
- **Duplikat identik lintas-referensi dihapus**: 16 baris (tersisa 299 baris)
- **Anomali Proksimat terdeteksi (`Ash + VM + FC > 105%`)**: 24 baris Manure (Ref `[26]`, basis `daf` dikonversi stoikiometri ke `db`)
- **Baris difilter karena Proksimat setelah konversi `daf -> db`**: 0 baris
- **Anomali Ultimat (`C + H + O + N + S + Ash < 90%` atau `> 105%`) difilter**: 22 baris (18 baris `< 90%`, 4 baris `> 105%`)
- **Jumlah baris akhir bersih (`biomass_clean.csv`)**: **277 baris** (retensi 87.94%)

## Distribusi Kategori pada Dataset Bersih
- **Husk/Shell/Pit**: 57 sampel
- **Grass/Plant**: 56 sampel
- **Untreated Wood**: 50 sampel
- **Straw (Stalk/Cob/Ear)**: 47 sampel
- **Organic Residue/Product**: 45 sampel
- **Manure**: 22 sampel

## Rentang Neraca Massa Dataset Bersih
- **Proksimat (`Ash + VM + FC`)**: 90.00% – 104.80%
- **Ultimat (`C + H + O + N + S + Ash`)**: 90.32% – 104.89%
