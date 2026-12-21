; NSIS installer for Sales Planner (free MUI2 graphical wizard)
; Build: makensis /DAPP_VERSION=1.0.0 installer\sales_planner.nsi

!include "MUI2.nsh"
!include "FileFunc.nsh"

!ifndef APP_VERSION
  !define APP_VERSION "1.0.0"
!endif
!define APP_NAME "Sales Planner"
!define APP_ID "SalesPlanner"
!define GUI_EXE "SalesPlannerGUI.exe"
!define CLI_EXE "SalesPlanner.exe"
!define ROOT ".."

Name "${APP_NAME}"
OutFile "${ROOT}\dist\installer\SalesPlannerSetup.exe"
InstallDir "$LOCALAPPDATA\Programs\${APP_ID}"
InstallDirRegKey HKCU "Software\${APP_ID}" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
Unicode True

!define MUI_ABORTWARNING
!define MUI_ICON "${NSISDIR}\Contrib\Graphics\Icons\modern-install.ico"
!define MUI_UNICON "${NSISDIR}\Contrib\Graphics\Icons\modern-uninstall.ico"
!define MUI_FINISHPAGE_RUN "$INSTDIR\SalesPlannerGUI\${GUI_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Запустить ${APP_NAME}"
!define MUI_FINISHPAGE_LINK "Открыть папку данных"
!define MUI_FINISHPAGE_LINK_LOCATION "$LOCALAPPDATA\${APP_ID}\data"

; --- Pages (graphical wizard) ---
!insertmacro MUI_PAGE_WELCOME
!if /FileExists "${ROOT}\LICENSE"
  !insertmacro MUI_PAGE_LICENSE "${ROOT}\LICENSE"
!else
  !if /FileExists "${ROOT}\THIRD_PARTY_NOTICES.md"
    !insertmacro MUI_PAGE_LICENSE "${ROOT}\THIRD_PARTY_NOTICES.md"
  !endif
!endif
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "Russian"
!insertmacro MUI_LANGUAGE "English"

; --- Install sections ---
Section "Sales Planner (программа)" SEC_MAIN
  SectionIn RO
  SetOutPath "$INSTDIR"

  ; Remove previous program files (keep user data in %LOCALAPPDATA%\SalesPlanner\data)
  RMDir /r "$INSTDIR\SalesPlannerGUI"
  RMDir /r "$INSTDIR\SalesPlanner"

  File /r "${ROOT}\dist\SalesPlannerGUI"
  File /r "${ROOT}\dist\SalesPlanner"
  File /nonfatal "${ROOT}\LICENSE"
  File /nonfatal "${ROOT}\THIRD_PARTY_NOTICES.md"

  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\${APP_NAME}"
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\${APP_NAME}.lnk" "$INSTDIR\SalesPlannerGUI\${GUI_EXE}" "" "$INSTDIR\SalesPlannerGUI\${GUI_EXE}" 0
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\Удалить ${APP_NAME}.lnk" "$INSTDIR\Uninstall.exe"

  WriteRegStr HKCU "Software\${APP_ID}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "DisplayName" "${APP_NAME}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "DisplayVersion" "${APP_VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "Publisher" "Sales Planner"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "DisplayIcon" "$INSTDIR\SalesPlannerGUI\${GUI_EXE}"
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}" "NoRepair" 1
SectionEnd

Section "Ярлык на рабочем столе" SEC_DESKTOP
  CreateShortCut "$DESKTOP\${APP_NAME}.lnk" "$INSTDIR\SalesPlannerGUI\${GUI_EXE}" "" "$INSTDIR\SalesPlannerGUI\${GUI_EXE}" 0
SectionEnd

Section "Ярлык CLI (консоль)" SEC_CLI
  CreateShortCut "$SMPROGRAMS\${APP_NAME}\${APP_NAME} (CLI).lnk" "$INSTDIR\SalesPlanner\${CLI_EXE}" "" "$INSTDIR\SalesPlanner\${CLI_EXE}" 0
SectionEnd

; --- Component descriptions ---
!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_MAIN} "Основные файлы Sales Planner (GUI и CLI). Обязательно."
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_DESKTOP} "Создать ярлык Sales Planner на рабочем столе."
  !insertmacro MUI_DESCRIPTION_TEXT ${SEC_CLI} "Создать ярлык консольной версии (SalesPlanner.exe) в меню Пуск."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  ; Remove program files only; keep %LOCALAPPDATA%\SalesPlanner\data (user data)
  RMDir /r "$INSTDIR\SalesPlannerGUI"
  RMDir /r "$INSTDIR\SalesPlanner"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\THIRD_PARTY_NOTICES.md"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  Delete "$DESKTOP\${APP_NAME}.lnk"
  RMDir /r "$SMPROGRAMS\${APP_NAME}"

  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\${APP_ID}"
  DeleteRegKey HKCU "Software\${APP_ID}"
SectionEnd
