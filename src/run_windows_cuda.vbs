Option Explicit
Dim shell, fso, root, launcher, exitCode, logPath
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
launcher = fso.BuildPath(root, "run_windows_cuda.bat")
logPath = fso.BuildPath(root, "desktop2stereo\logs\launcher_stderr.log")
shell.CurrentDirectory = root
shell.Environment("PROCESS")("D2S_LAUNCH_HIDDEN") = "1"
exitCode = shell.Run(Chr(34) & launcher & Chr(34), 0, True)
If exitCode <> 0 Then
    MsgBox "Desktop2Stereo could not start. Check " & logPath, vbExclamation, "Desktop2Stereo startup"
End If
WScript.Quit exitCode
