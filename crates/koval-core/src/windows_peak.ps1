# Prints the peak working set of one run, in KB. The paths arrive in the environment, which the
# measured program never sees.
# Looking for a command reads every module installed, which can take longer than the measurement.
$env:PSModulePath = "$PSHOME\Modules"
$limit = [int]$env:KOVAL_PEAK_MS
$clock = [System.Diagnostics.Stopwatch]::StartNew()
function Get-TimeLeft { [math]::Max(0, $limit - $clock.ElapsedMilliseconds) }

# Windows keeps the peak of a process that has ended for as long as somebody holds its handle, and
# only this call reads it then.
$native = $null
try {
    $native = Add-Type -PassThru -Namespace Koval -Name Memory -MemberDefinition @'
[StructLayout(LayoutKind.Sequential)]
public struct Counters {
    public uint Size;
    public uint PageFaults;
    public UIntPtr PeakWorkingSet, WorkingSet, PeakPaged, Paged, PeakNonPaged, NonPaged, Pagefile, PeakPagefile;
}
[DllImport("kernel32.dll", EntryPoint = "K32GetProcessMemoryInfo")]
static extern bool Read(IntPtr process, out Counters counters, uint size);
public static ulong Peak(IntPtr process) {
    Counters counters;
    uint size = (uint)Marshal.SizeOf(typeof(Counters));
    return Read(process, out counters, size) ? counters.PeakWorkingSet.ToUInt64() : 0;
}
'@ | Where-Object { $_.Name -eq 'Memory' }
} catch {}

# With a UTF-8 console the runtime would write a byte order mark before the input.
try { [Console]::InputEncoding = New-Object System.Text.UTF8Encoding $false } catch {}

$info = New-Object System.Diagnostics.ProcessStartInfo
$info.FileName = $env:KOVAL_PEAK_PROGRAM
$info.UseShellExecute = $false
$info.RedirectStandardInput = $true
$info.RedirectStandardOutput = $true
$info.EnvironmentVariables.Clear()
$info.EnvironmentVariables['SystemRoot'] = $env:SystemRoot
$info.EnvironmentVariables['LANG'] = 'C'
$info.EnvironmentVariables['LC_ALL'] = 'C'
$info.EnvironmentVariables['TZ'] = 'UTC'
foreach ($name in "$env:KOVAL_PEAK_KEEP".Split(';')) {
    if ($name) { $info.EnvironmentVariables[$name] = [Environment]::GetEnvironmentVariable($name) }
}
$info.Arguments = "$env:KOVAL_PEAK_ARGS"
if ($env:KOVAL_PEAK_DIR) { $info.WorkingDirectory = $env:KOVAL_PEAK_DIR }

$source = [System.IO.File]::OpenRead($env:KOVAL_PEAK_INPUT)
$clock.Restart()
$process = [System.Diagnostics.Process]::Start($info)
$handle = $process.Handle
# Both copies run at once, so neither side can block on a full pipe.
$output = $process.StandardOutput.BaseStream.CopyToAsync([System.IO.Stream]::Null)
$written = $source.CopyToAsync($process.StandardInput.BaseStream)
# A program may end without reading everything, which is not an error here.
try { $arrived = $written.Wait([int](Get-TimeLeft)) } catch { $arrived = $true }
$peak = 0
if ($arrived) {
    # Without the native call this is the last moment the process is known to be alive.
    try { $process.Refresh(); $peak = $process.PeakWorkingSet64 } catch {}
    try { $process.StandardInput.Close() } catch {}
    $arrived = $process.WaitForExit([int](Get-TimeLeft))
}
if (-not $arrived) {
    try { $process.Kill() } catch {}
    exit 124
}
if ($process.ExitCode -ne [int]"$env:KOVAL_PEAK_EXIT") { exit 1 }
if ($native) { $peak = [math]::Max($peak, $native::Peak($handle)) }
[Console]::Out.WriteLine([math]::Floor($peak / 1024))
