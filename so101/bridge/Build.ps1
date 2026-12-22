$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$fx = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319'
$refs = @('System.Runtime','System.Runtime.InteropServices.WindowsRuntime','System.Runtime.WindowsRuntime','System.Runtime.Extensions','System.Threading.Tasks','System.Collections','System.ObjectModel','System.Threading') | ForEach-Object {"/r:$fx\$_.dll"}
$meta = @('Foundation','Media','Devices','Graphics','Storage','System','Security','ApplicationModel') | ForEach-Object {"/r:C:\Windows\System32\WinMetadata\Windows.$_.winmd"}
& "$fx\csc.exe" /nologo /utf8output /target:exe /out:DualFrames.exe $refs $meta DualFrames.cs
if($LASTEXITCODE -ne 0){throw 'DualFrames compilation failed'}
