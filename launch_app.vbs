Option Explicit
Dim WshShell, fso, scriptDir, i

Set WshShell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
WshShell.CurrentDirectory = scriptDir

Function CheckServer()
    On Error Resume Next
    Dim xmlHttp
    Set xmlHttp = CreateObject("MSXML2.ServerXMLHTTP.6.0")
    xmlHttp.Open "GET", "http://localhost:3050/api/analytics", False
    xmlHttp.setTimeouts 500, 500, 500, 500
    xmlHttp.Send
    If Err.Number = 0 And xmlHttp.Status = 200 Then
        CheckServer = True
    Else
        CheckServer = False
    End If
    Set xmlHttp = Nothing
    On Error GoTo 0
End Function

' If the server is not active on port 3050, launch it silently in the background
If Not CheckServer() Then
    WshShell.Run "cmd /c node server.js", 0, False

    ' Wait up to 10 seconds for the server to come online
    For i = 1 To 20
        WScript.Sleep 500
        If CheckServer() Then Exit For
    Next
End If

' Brief pause to ensure clean network socket readiness
WScript.Sleep 400

' Open the web application in default browser
WshShell.Run "http://localhost:3050"
