# Speaks each test instruction to a 16 kHz mono WAV with the built-in Windows voice.
Add-Type -AssemblyName System.Speech
$lines = @("click the K button", "click A then F then C", "open the start menu", "click D no H", "type hello world and press enter", "scroll down", "stop")
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$i = 0
foreach ($l in $lines) {
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SetOutputToWaveFile("$PSScriptRoot\audio\$i.wav", $fmt)
  $s.Speak($l); $s.Dispose()
  Set-Content "$PSScriptRoot\audio\$i.txt" $l
  $i++
}
