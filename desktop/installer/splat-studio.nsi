; Splat Studio Per-User Windows Installer (NSIS 3.x)
; Installs to %LOCALAPPDATA%\Programs\SplatStudio without UAC elevation.

Unicode True
SetCompressor /SOLID lzma
SetCompressorDictSize 32

!include "MUI2.nsh"
!include "nsDialogs.nsh"
!include "LogicLib.nsh"
!include "FileFunc.nsh"

!ifndef VERSION
  !define VERSION "0.1.0"
!endif

!ifndef STAGE_DIR
  !define STAGE_DIR "staging"
!endif

!ifndef OUT_EXE
  !define OUT_EXE "SplatStudio-Setup-${VERSION}-x64.exe"
!endif

!define APP_NAME "Splat Studio"
!define APP_EXE "splat-studio.exe"
!define REG_APP_KEY "Software\SplatStudio"
!define REG_UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\SplatStudio"

Name "${APP_NAME} ${VERSION}"
OutFile "${OUT_EXE}"
InstallDir "$LOCALAPPDATA\Programs\SplatStudio"
InstallDirRegKey HKCU "${REG_APP_KEY}" "InstallDir"
RequestExecutionLevel user
ShowInstDetails show
ShowUnInstDetails show

; Modern UI configuration
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Launch ${APP_NAME}"

; Installer pages
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

; Uninstaller pages
!insertmacro MUI_UNPAGE_CONFIRM
UninstPage custom un.ModelsPageCreate un.ModelsPageLeave
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH

!insertmacro MUI_LANGUAGE "English"

Var DeleteModelsCheckbox
Var DeleteModelsState

Function .onInit
  SetShellVarContext current
FunctionEnd

Section "Splat Studio" SecMain
  SetShellVarContext current
  SetOutPath "$INSTDIR"

  File "${STAGE_DIR}\${APP_EXE}"
  File "${STAGE_DIR}\DirectML.dll"
  File /nonfatal "${STAGE_DIR}\onnxruntime.dll"
  File "${STAGE_DIR}\manifest.json"

  WriteUninstaller "$INSTDIR\Uninstall.exe"

  ; Start Menu and Desktop shortcuts (per-user)
  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0
  CreateShortcut "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\${APP_EXE}" 0

  ; Per-user uninstall & install-dir registry keys
  WriteRegStr HKCU "${REG_APP_KEY}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "Publisher" "${APP_NAME}"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\${APP_EXE}"
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "${REG_UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
  WriteRegDWORD HKCU "${REG_UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${REG_UNINSTALL_KEY}" "NoRepair" 1

  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  IntFmt $0 "0x%08X" $0
  WriteRegDWORD HKCU "${REG_UNINSTALL_KEY}" "EstimatedSize" "$0"
SectionEnd

Function un.onInit
  SetShellVarContext current
  StrCpy $DeleteModelsState ${BST_UNCHECKED}
FunctionEnd

Function un.ModelsPageCreate
  !insertmacro MUI_HEADER_TEXT "Remove Cached ONNX Models" "Choose whether to delete downloaded ONNX model weights."
  nsDialogs::Create 1018
  Pop $0
  ${If} $0 == error
    Abort
  ${EndIf}

  ${NSD_CreateLabel} 0 0 100% 28u "Downloaded ONNX models (~2.3 GB) are stored in:$\r$\n$LOCALAPPDATA\SplatStudio\models\"
  Pop $0

  ${NSD_CreateCheckbox} 0 36u 100% 14u "Also delete downloaded ONNX models ($LOCALAPPDATA\SplatStudio\models\)"
  Pop $DeleteModelsCheckbox
  ${NSD_SetState} $DeleteModelsCheckbox $DeleteModelsState

  nsDialogs::Show
FunctionEnd

Function un.ModelsPageLeave
  ${NSD_GetState} $DeleteModelsCheckbox $DeleteModelsState
FunctionEnd

Section "Uninstall"
  SetShellVarContext current

  Delete "$INSTDIR\${APP_EXE}"
  Delete "$INSTDIR\DirectML.dll"
  Delete "$INSTDIR\onnxruntime.dll"
  Delete "$INSTDIR\manifest.json"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  Delete "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk"
  Delete "$SMPROGRAMS\${APP_NAME}\Uninstall ${APP_NAME}.lnk"
  RMDir "$SMPROGRAMS\${APP_NAME}"
  Delete "$DESKTOP\${APP_NAME}.lnk"

  DeleteRegKey HKCU "${REG_UNINSTALL_KEY}"
  DeleteRegKey HKCU "${REG_APP_KEY}"

  ${If} $DeleteModelsState == ${BST_CHECKED}
    RMDir /r "$LOCALAPPDATA\SplatStudio\models"
    RMDir "$LOCALAPPDATA\SplatStudio"
  ${EndIf}
SectionEnd
