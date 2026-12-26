$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime]
$lang=[Windows.Globalization.Language,Windows.Globalization,ContentType=WindowsRuntime]::new("zh-Hans-CN")
$engine=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]::TryCreateFromLanguage($lang)
$method=[System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {$_.Name -eq "AsTask" -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like "IAsyncOperation?1"} | Select-Object -First 1
function Wait-WinOcrOperation($op,[Type]$t){$method.MakeGenericMethod($t).Invoke($null,@($op)).GetAwaiter().GetResult()}
if (!$engine) { throw 'Missing Windows zh-Hans-CN OCR language pack' }
while ($null -ne ($line = [Console]::ReadLine())) {
    $stream = $bitmap = $null
    try {
        $memory = [IO.MemoryStream]::new([Convert]::FromBase64String($line))
        $stream = [IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($memory)
        $decoder = Wait-WinOcrOperation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Wait-WinOcrOperation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $result = Wait-WinOcrOperation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        $lines = foreach ($row in $result.Lines) {
            $boxes = foreach ($word in $row.Words) {
                $rect = $word.BoundingRect
                ,@($rect.X, $rect.Y, $rect.Width, $rect.Height)
            }
            @{text=$row.Text; boxes=@($boxes)}
        }
        $answer = @{lines=@($lines); status='ok'}
    } catch {
        $answer = @{status='error'; reason='recognition_failed'}
    } finally {
        if ($bitmap) { $bitmap.Dispose() }
        if ($stream) { $stream.Dispose() }
    }
    [Console]::WriteLine(($answer | ConvertTo-Json -Depth 6 -Compress))
}
