# Machine settings for the Final Project (values from the Project 1 hardware record).
# Intel Core Ultra 7 155H: 6 P-cores (2 threads each), 8 E-cores, 2 LP E-cores.
# One thread per physical P-core, so the masks use only the first logical processor of each core.
# On another machine these masks must be changed: run Coreinfo, pick one logical processor per
# P-core, and set bit n for logical processor n.

$LlamaBin = "C:\Users\roop1\llama.cpp\build\bin\Release"      # llama.cpp build b12431, commit a946eb541
$Model    = "$PSScriptRoot\..\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
$HfModel  = "$PSScriptRoot\..\models\Llama-3.2-1B-Instruct"

$ThreadMasks = @{
    1 = "0x1"
    2 = "0x401"
    3 = "0x1401"
    4 = "0x5401"
    5 = "0x15401"
    6 = "0x55401"
}
$Threads = 6
$CpuMask = $ThreadMasks[$Threads]
