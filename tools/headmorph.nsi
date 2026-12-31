; One file: unpacks itself on first run, then opens the control window. Built by build_windows.py.
Unicode true
!ifdef FAST
  SetCompressor zlib
!else
  SetCompressor /SOLID lzma
  SetCompressorDictSize 64
!endif
!include LogicLib.nsh
!include FileFunc.nsh

!define HOME "$LOCALAPPDATA\headmorph"
; Always the same folder, because Windows ties firewall permission to the path.
!define APP "${HOME}\app"

Name "headmorph"
Caption "headmorph"
OutFile "${OUT}"
Icon "${STAGE_ICON}"
RequestExecutionLevel user
ManifestDPIAware true
ManifestSupportedOS all
XPStyle on
ShowInstDetails nevershow
AutoCloseWindow true
BrandingText " "
SubCaption 3 ": first run"
CompletedText "Ready"
VIProductVersion "${VERSION}.0"
VIAddVersionKey ProductName "headmorph"
VIAddVersionKey FileDescription "headmorph"
VIAddVersionKey FileVersion "${VERSION}"
VIAddVersionKey LegalCopyright "See THIRD_PARTY.md for bundled software"

Page instfiles "" HideButtons

Function HideButtons ; nothing here can be cancelled, so don't show greyed-out buttons
  GetDlgItem $0 $HWNDPARENT 1
  ShowWindow $0 0
  GetDlgItem $0 $HWNDPARENT 2
  ShowWindow $0 0
  GetDlgItem $0 $HWNDPARENT 3
  ShowWindow $0 0
FunctionEnd

!macro Launch
  SetOutPath "${HOME}"
  Exec '"${APP}\pythonw.exe" -I -m headmorph.launcher'
!macroend

; Leaves nothing half-finished behind, and puts the version that worked before back.
Function UndoUnpack
  SetOutPath "$TEMP" ; a folder can't be deleted while it is the current one
  RMDir /r "${APP}"
  ${If} ${FileExists} "${HOME}\app-old\*.*"
    Rename "${HOME}\app-old" "${APP}"
  ${EndIf}
FunctionEnd

Var Moved ; set once the app folder is ours to fill, and so ours to clean up
Function .onInstFailed ; the disk filled up part-way, for example
  ${If} $Moved == "yes"
    Call UndoUnpack
  ${EndIf}
  MessageBox MB_OK|MB_ICONSTOP "headmorph could not be unpacked. This usually means the disk is full: it needs about ${ROOM_MB} MB free while unpacking." /SD IDOK
  SetErrorLevel 2
  Quit
FunctionEnd

; Stops with a clear message when DIR's drive has less than MB free. An unreadable drive counts as fine.
!macro NeedSpace DIR MB
  ${GetRoot} "${DIR}" $4
  ClearErrors
  ${DriveSpace} "$4\" "/D=F /S=M" $5
  ${IfNot} ${Errors}
  ${AndIf} $5 < ${MB}
    MessageBox MB_OK|MB_ICONSTOP "headmorph needs ${MB} MB free on drive $4 to unpack, and there is only $5 MB. Free some space, then open headmorph again." /SD IDOK
    SetErrorLevel 2
    Quit
  ${EndIf}
!macroend

Function .onInit
  ; A second double-click while the first is still unpacking would fight over the same files.
  System::Call 'kernel32::CreateMutex(p 0, i 0, t "headmorph-unpack") p .r1 ?e'
  Pop $0
  ${If} $0 = 183
    SetErrorLevel 0
    Quit
  ${EndIf}
  ; "ready" is written last and names the version, so a half-finished unpack never counts.
  ClearErrors
  FileOpen $0 "${APP}\ready" r
  ${IfNot} ${Errors}
    FileRead $0 $1
    FileClose $0
    ${If} $1 == "${HASH}"
      !insertmacro Launch
      SetErrorLevel 0
      Quit
    ${EndIf}
  ${EndIf}
FunctionEnd

Section
  SetDetailsPrint textonly
  DetailPrint "Unpacking headmorph. This only happens once."
  SetDetailsPrint none

  ; Windows' own error for a full disk only says a file could not be written, so check first. The data is
  ; decompressed into TEMP and then copied, so it briefly takes up its size twice.
  CreateDirectory "${HOME}"
  ${GetRoot} "$TEMP" $6
  ${GetRoot} "${HOME}" $7
  ${If} $6 == $7
    !insertmacro NeedSpace "${HOME}" ${ROOM_MB}
  ${Else}
    !insertmacro NeedSpace "${HOME}" ${HALF_MB}
    !insertmacro NeedSpace "$TEMP" ${HALF_MB}
  ${EndIf}

  ; Move any other version aside, once it isn't running. Windows allows the move even while it is, which
  ; would break it, so first ask to write to a file that every running copy has loaded.
  RMDir /r "${HOME}\app-old"
  ${If} ${FileExists} "${APP}\*.*"
    StrCpy $2 0
    ${Do}
      StrCpy $3 "free"
      ${If} ${FileExists} "${APP}\python312.dll"
        ClearErrors
        FileOpen $0 "${APP}\python312.dll" a
        ${If} ${Errors} ; reading the flag also clears it
          StrCpy $3 "in use"
        ${Else}
          FileClose $0
        ${EndIf}
      ${EndIf}
      ${If} $3 == "free"
        ClearErrors
        Rename "${APP}" "${HOME}\app-old"
        ${IfNot} ${Errors}
          ${ExitDo}
        ${EndIf}
      ${EndIf}
      IntOp $2 $2 + 1
      ${If} $2 < 10 ; virus scanners can hold files for a moment
        Sleep 300
        ${Continue}
      ${EndIf}
      StrCpy $2 0
      MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION "An older version of headmorph is open. Close it, then choose Retry." /SD IDCANCEL IDRETRY +3
      SetErrorLevel 3
      Quit
    ${Loop}
  ${EndIf}

  StrCpy $Moved "yes"
  ClearErrors
  SetOutPath "${APP}"
  SetOverwrite try ; report a file that can't be written below, instead of asking about each one
  File /r /x .DS_Store "${STAGE}/*"
  ${If} ${Errors}
    Call UndoUnpack
    MessageBox MB_OK|MB_ICONSTOP "headmorph could not be unpacked: some files could not be written. Check that the disk isn't full and that antivirus isn't blocking headmorph, then try again." /SD IDOK
    SetErrorLevel 2
    Quit
  ${EndIf}
  FileOpen $0 "${APP}\ready" w
  FileWrite $0 "${HASH}"
  FileClose $0
  RMDir /r "${HOME}\app-old"
  !insertmacro Launch
SectionEnd
