; QuokkaForm Images To Mesh Expert: Windows installer (Inno Setup 6.4 or newer).
;
; Build:  1. powershell -ExecutionPolicy Bypass -File installer\build_zip.ps1
;            (makes dist\QuokkaForm\, the files packed below)
;         2. open this file in Inno Setup 6 and press Build > Compile
;            (or: build_zip.ps1 -Installer, or ISCC.exe installer\QuokkaForm.iss)
;         -> installer\Output\QuokkaForm-Setup-<version>.exe
;
; Per-user install, no admin rights: %LOCALAPPDATA%\Programs\QuokkaForm.
; After copying the files it runs installer\setup_runtime.ps1 in a console
; window: Python 3.10 (uv), the packages, the GPU components and, if ticked,
; the AI models. The uninstaller removes the program and its Python runtime;
; downloaded models, settings and outputs stay unless the user ticks them.
; Not code-signed: Windows SmartScreen shows "Windows protected your PC" ->
; click "More info" -> "Run anyway".

#define AppName "QuokkaForm"
#define AppFullName "QuokkaForm Images To Mesh Expert"
; Keep in sync with app/version.py (tests/test_installer_files.py checks it)
#define AppVersion "2.0.0-beta"
#define AppNumericVersion "2.0.0"
#define AppEdition "Expert"
#define AppPublisher "Perth Resoles"
#define SourceDir "..\dist\QuokkaForm"
#define AppIcon "app\assets\quokkaform.ico"
#define RuntimeDir "{localappdata}\QuokkaForm\runtime"
#define PythonW "{localappdata}\QuokkaForm\runtime\venv\Scripts\pythonw.exe"
#define AppUserModelID "PerthResoles.QuokkaForm"

[Setup]
AppId={{63F6A6D6-7F24-49B2-BDBF-247F132F2EF4}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppFullName} {#AppVersion}
; In-place upgrade over 0.9.x: same AppId, same install dir and the same
; %LOCALAPPDATA%\QuokkaForm data dir, so the Python runtime and the models are reused
AppPublisher={#AppPublisher}
AppCopyright=Copyright (c) {#AppPublisher}. Free for non-commercial use.
VersionInfoVersion={#AppNumericVersion}
VersionInfoTextVersion={#AppVersion} {#AppEdition}
VersionInfoCompany={#AppPublisher}
VersionInfoDescription={#AppFullName} Setup
VersionInfoProductName={#AppFullName}
; per user, never asks for admin rights
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
LicenseFile={#SourceDir}\LICENSE_AND_NOTICES.txt
SetupIconFile={#SourceDir}\{#AppIcon}
UninstallDisplayIcon={app}\{#AppIcon}
UninstallDisplayName={#AppFullName}
WizardStyle=modern
OutputDir=Output
OutputBaseFilename=QuokkaForm-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; app/desktop.py holds this mutex while the window is open
AppMutex=QuokkaFormDesktop
CloseApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "downloadmodels"; Description: "Download the AI models during setup (about 4.3 GB; otherwise later in the app)"; GroupDescription: "Models:"

[InstallDelete]
; an update replaces these folders completely (no stale files from older versions)
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\TRELLIS"
Type: filesandordirs; Name: "{app}\installer"
Type: filesandordirs; Name: "{app}\wheels"
Type: filesandordirs; Name: "{app}\tools"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\QuokkaForm"; Filename: "{#PythonW}"; Parameters: """{app}\app\desktop.py"""; WorkingDir: "{app}"; IconFilename: "{app}\{#AppIcon}"; Comment: "{#AppFullName}"; AppUserModelID: "{#AppUserModelID}"
Name: "{group}\QuokkaForm Setup (repair)"; Filename: "{app}\QuokkaForm Setup.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\{#AppIcon}"; Comment: "Install or repair Python, the packages and the models"
Name: "{group}\QuokkaForm licences"; Filename: "{app}\LICENSE_AND_NOTICES.txt"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\QuokkaForm"; Filename: "{#PythonW}"; Parameters: """{app}\app\desktop.py"""; WorkingDir: "{app}"; IconFilename: "{app}\{#AppIcon}"; Comment: "{#AppFullName}"; AppUserModelID: "{#AppUserModelID}"; Tasks: desktopicon

[Run]
; First-run setup in a console window, so its progress is visible.
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\setup_runtime.ps1"" -FromInstaller -Models yes"; WorkingDir: "{app}"; StatusMsg: "Setting up Python, the packages and the AI models (see the console window)..."; Flags: waituntilterminated; Tasks: downloadmodels
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\installer\setup_runtime.ps1"" -FromInstaller -Models no"; WorkingDir: "{app}"; StatusMsg: "Setting up Python and the packages (see the console window)..."; Flags: waituntilterminated; Tasks: not downloadmodels
Filename: "{#PythonW}"; Parameters: """{app}\app\desktop.py"""; WorkingDir: "{app}"; Description: "Start QuokkaForm"; Flags: postinstall nowait skipifsilent; Check: RuntimeReady

[UninstallDelete]
; __pycache__ and anything else Python wrote into the program folder
Type: filesandordirs; Name: "{app}"

[Code]
const
  WebView2ClientKey = 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  WebView2BootstrapperUrl = 'https://go.microsoft.com/fwlink/p/?LinkId=2124703';

var
  DownloadPage: TDownloadWizardPage;
  DeleteModels, DeleteSettings, DeleteOutputs: Boolean;

{ ---------------------------------------------------------------- install }

function HasWebView2Value(RootKey: Integer): Boolean;
var
  Version: String;
begin
  Result := RegQueryStringValue(RootKey, WebView2ClientKey, 'pv', Version) and (Version <> '') and (Version <> '0.0.0.0');
end;

function WebView2Installed: Boolean;
begin
  Result := HasWebView2Value(HKLM32) or HasWebView2Value(HKLM64) or HasWebView2Value(HKCU);
end;

{ The Start QuokkaForm checkbox only makes sense after a successful setup. }
function RuntimeReady: Boolean;
begin
  Result := FileExists(ExpandConstant('{#RuntimeDir}\venv\quokkaform-setup.json'));
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage(SetupMessage(msgWizardPreparing), 'Downloading the Microsoft Edge WebView2 Runtime...', nil);
end;

{ Offer the WebView2 runtime (QuokkaForm's window needs it) before installing. }
function NextButtonClick(CurPageID: Integer): Boolean;
var
  ResultCode: Integer;
begin
  Result := True;
  if (CurPageID <> wpReady) or WebView2Installed then
    Exit;
  if SuppressibleMsgBox('QuokkaForm shows its window with the Microsoft Edge WebView2 Runtime, which is not installed on this PC.'
      + #13#10#13#10 + 'Download and install it now? (Free, from Microsoft.)', mbConfirmation, MB_YESNO, IDYES) <> IDYES then
  begin
    SuppressibleMsgBox('QuokkaForm will be installed, but its window will not open until the WebView2 Runtime is installed:'
      + #13#10 + 'https://developer.microsoft.com/microsoft-edge/webview2/', mbInformation, MB_OK, IDOK);
    Exit;
  end;
  DownloadPage.Clear;
  DownloadPage.Add(WebView2BootstrapperUrl, 'MicrosoftEdgeWebview2Setup.exe', '');
  DownloadPage.Show;
  try
    try
      DownloadPage.Download;
      if not Exec(ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe'), '/silent /install', '', SW_SHOW,
                  ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then
        SuppressibleMsgBox('The WebView2 Runtime could not be installed (code ' + IntToStr(ResultCode) + '). '
          + 'Install it later from https://developer.microsoft.com/microsoft-edge/webview2/', mbError, MB_OK, IDOK);
    except
      SuppressibleMsgBox('Downloading the WebView2 Runtime failed: ' + GetExceptionMessage + #13#10
        + 'Install it later from https://developer.microsoft.com/microsoft-edge/webview2/', mbError, MB_OK, IDOK);
    end;
  finally
    DownloadPage.Hide;
  end;
end;

{ -------------------------------------------------------------- uninstall }

{ Ask what else to delete. Unticked = kept. Silent uninstall keeps everything. }
function InitializeUninstall: Boolean;
var
  Form: TSetupForm;
  Info: TNewStaticText;
  CbModels, CbSettings, CbOutputs: TNewCheckBox;
  OkButton, CancelButton: TNewButton;
  Y: Integer;
begin
  Result := True;
  DeleteModels := False;
  DeleteSettings := False;
  DeleteOutputs := False;
  if UninstallSilent then
    Exit;

  Form := CreateCustomForm(ScaleX(500), ScaleY(190), False, False);
  try
    Form.Caption := 'Uninstall QuokkaForm';
    Form.Position := poScreenCenter;

    Info := TNewStaticText.Create(Form);
    Info.Parent := Form;
    Info.AutoSize := False;
    Info.WordWrap := True;
    Info.Left := ScaleX(16);
    Info.Top := ScaleY(16);
    Info.Width := Form.ClientWidth - ScaleX(32);
    Info.Height := ScaleY(44);
    Info.Caption := 'QuokkaForm and its Python runtime will be removed. Your downloaded models, settings and '
      + 'outputs are kept unless you tick them here:';

    Y := ScaleY(66);
    CbModels := TNewCheckBox.Create(Form);
    CbModels.Parent := Form;
    CbModels.Left := ScaleX(16);
    CbModels.Top := Y;
    CbModels.Width := Form.ClientWidth - ScaleX(32);
    CbModels.Height := ScaleY(20);
    CbModels.Caption := 'Delete the downloaded AI models (%LOCALAPPDATA%\QuokkaForm\models, about 4.3 GB)';

    CbSettings := TNewCheckBox.Create(Form);
    CbSettings.Parent := Form;
    CbSettings.Left := ScaleX(16);
    CbSettings.Top := Y + ScaleY(28);
    CbSettings.Width := Form.ClientWidth - ScaleX(32);
    CbSettings.Height := ScaleY(20);
    CbSettings.Caption := 'Delete my remembered settings (%APPDATA%\QuokkaForm)';

    CbOutputs := TNewCheckBox.Create(Form);
    CbOutputs.Parent := Form;
    CbOutputs.Left := ScaleX(16);
    CbOutputs.Top := Y + ScaleY(56);
    CbOutputs.Width := Form.ClientWidth - ScaleX(32);
    CbOutputs.Height := ScaleY(20);
    CbOutputs.Caption := 'Delete ALL my 3D models in Documents\QuokkaForm\outputs';

    OkButton := TNewButton.Create(Form);
    OkButton.Parent := Form;
    OkButton.Caption := 'Uninstall';
    OkButton.Width := ScaleX(90);
    OkButton.Height := ScaleY(26);
    OkButton.Left := Form.ClientWidth - ScaleX(16 + 90 + 8 + 90);
    OkButton.Top := Form.ClientHeight - ScaleY(42);
    OkButton.ModalResult := mrOk;
    OkButton.Default := True;

    CancelButton := TNewButton.Create(Form);
    CancelButton.Parent := Form;
    CancelButton.Caption := 'Cancel';
    CancelButton.Width := ScaleX(90);
    CancelButton.Height := ScaleY(26);
    CancelButton.Left := Form.ClientWidth - ScaleX(16 + 90);
    CancelButton.Top := Form.ClientHeight - ScaleY(42);
    CancelButton.ModalResult := mrCancel;
    CancelButton.Cancel := True;

    Result := Form.ShowModal = mrOk;
    if Result then
    begin
      DeleteModels := CbModels.Checked;
      DeleteSettings := CbSettings.Checked;
      DeleteOutputs := CbOutputs.Checked;
    end;
  finally
    Form.Free;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  if CurUninstallStep <> usPostUninstall then
    Exit;
  Data := ExpandConstant('{localappdata}\QuokkaForm');
  { always: the Python runtime, download cache, logs and the window profile }
  DelTree(Data + '\runtime', True, True, True);
  DelTree(Data + '\cache', True, True, True);
  DelTree(Data + '\logs', True, True, True);
  DelTree(Data + '\webview', True, True, True);
  if DeleteModels then
    DelTree(Data + '\models', True, True, True);
  RemoveDir(Data);  { only succeeds when nothing is left }
  if DeleteSettings then
    DelTree(ExpandConstant('{userappdata}\QuokkaForm'), True, True, True);
  if DeleteOutputs then
  begin
    DelTree(ExpandConstant('{userdocs}\QuokkaForm\outputs'), True, True, True);
    RemoveDir(ExpandConstant('{userdocs}\QuokkaForm'));
  end;
end;
