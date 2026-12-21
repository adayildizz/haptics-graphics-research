# Re-enable the generator's USB Ethernet adapter (Realtek USB FE, RTL8152), left disabled on 21 Dec 2026 by the
# network troubleshooter's "Reset adapter" repair. Run elevated; the result goes to enable_generator_adapter.log.
$id = 'USB\VID_0BDA&PID_8152\00E04C36180A'
$key = 'HKLM:\SYSTEM\CurrentControlSet\Enum\USB\VID_0BDA&PID_8152\00E04C36180A'
$log = Join-Path $PSScriptRoot 'enable_generator_adapter.log'
Start-Transcript -Path $log -Force | Out-Null
"ConfigFlags before: $((Get-ItemProperty $key).ConfigFlags)  (1 = disabled, 0 = enabled)"
pnputil /enable-device "$id"
try { Enable-PnpDevice -InstanceId $id -Confirm:$false -ErrorAction Stop; 'Enable-PnpDevice: ok' } catch { "Enable-PnpDevice: $($_.Exception.Message)" }
$flags = (Get-ItemProperty $key -ErrorAction SilentlyContinue).ConfigFlags
"ConfigFlags after: $flags"
if ($flags -band 1) {
    # Still disabled: remove the stale entry; Windows makes a new, enabled one when the adapter is plugged in again.
    pnputil /remove-device "$id"
    'Removed the disabled entry; it will be re-created, enabled, at the next plug-in.'
}
'Now unplug the USB Ethernet adapter, wait 5 s, and plug it back in.'
Stop-Transcript | Out-Null
