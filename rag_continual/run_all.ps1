# Chạy lại toàn bộ phép đo numpy + pandas. Mặc định ghi vào thư mục mới, không đè kết quả cũ trong results/.
#   .\run_all.ps1
#   .\run_all.ps1 -Out results_lan2 -Models deepseek-1.3b
# Bị ngắt giữa chừng thì chạy lại đúng lệnh đó: các mẫu đã sinh được đọc lại từ <Out>/generations/.
param([string]$Out = "results_chay_lai", [string[]]$Models = @("deepseek-1.3b", "qwen-1.5b"))
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location $PSScriptRoot
$env:RAG_RESULTS = $Out

function Invoke-Step([string]$Title) {
    Write-Host "`n=== $Title" -ForegroundColor Cyan
    & python @args
    if ($LASTEXITCODE -ne 0) { throw "Lỗi ở bước: $Title" }
}
try {
    foreach ($m in $Models) {
        if (-not (Test-Path ".cache/models/$m/config.json")) { Invoke-Step "Tải model $m" generation/download_models.py $m }
    }
    Invoke-Step "1. Kiểm thử bộ chấm" evaluation/test_score.py
    Invoke-Step "2. Sinh code và chấm điểm" run_experiment.py @Models
    Invoke-Step "3. Bảng chi tiết từng model" evaluation/report.py @Models | Out-File "$Out/bang_chi_tiet.md" -Encoding utf8
    Invoke-Step "4. Bảng so sánh metric" evaluation/compare.py | Out-Null
    Invoke-Step "5. Xuất code trước và sau khi áp dụng" evaluation/export_code.py
} finally { Remove-Item Env:RAG_RESULTS }
Write-Host "`nXong. Mở: $Out/KET_QUA.md và $Out/so_sanh/" -ForegroundColor Green
