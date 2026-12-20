; Lethe 0.1.0
; Per-user install, no elevation, bootstrap first-run environment, upgrade in place.

[Setup]
AppId=1e3c23c2-2a1c-4e3d-abf0-069162e1edf0
AppName=Lethe
AppVersion=0.1.0
AppVerName=Lethe 0.1.0
AppPublisher=Lethe
AppPublisherURL=https://github.com/R0U5/Lethe
AppSupportURL=https://github.com/R0U5/Lethe/issues
AppUpdatesURL=https://github.com/R0U5/Lethe/releases
VersionInfoVersion=0.1.0
VersionInfoCompany=Lethe
VersionInfoDescription=Lethe Setup
DefaultDirName={localappdata}\Programs\Lethe
DefaultGroupName=Lethe
DisableProgramGroupPage=yes
DisableDirPage=auto
UsePreviousAppDir=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=Lethe-Setup-0.1.0
SetupIconFile=assets\app.ico
WizardStyle=modern
WizardImageFile=assets\wizard.bmp
WizardSmallImageFile=assets\wizard_small.bmp
Compression=lzma2/max
SolidCompression=yes
MinVersion=10.0
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
SetupLogging=yes
UninstallDisplayIcon={app}\packaging\bootstrap.cmd
UninstallDisplayName=Lethe
ChangesAssociations=no
; Signing is off by default. Configure a sign tool in Inno, then uncomment:
;SignTool=signtool
;SignedUninstaller=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs restartreplace

[Icons]
Name: "{group}\Lethe"; Filename: "{app}\packaging\bootstrap.cmd"; WorkingDir: "{app}"; Comment: "Launch Lethe"
Name: "{autodesktop}\Lethe"; Filename: "{app}\packaging\bootstrap.cmd"; WorkingDir: "{app}"; Tasks: desktopicon; Comment: "Launch Lethe"

[Run]
Filename: "{app}\packaging\bootstrap.cmd"; Description: "{cm:LaunchProgram,Lethe}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
procedure WriteVersionInfoFile;
var
  VersionInfo: String;
  VersionInfoFile: String;
  Timestamp: String;
begin
  Timestamp := GetDateTimeString('yyyy-mm-dd hh:nn:ss', '-', ':');
  VersionInfo := '{' + #13#10 +
                 '  "app": "lethe",' + #13#10 +
                 '  "version": "0.1.0",' + #13#10 +
                 '  "installed": "' + Timestamp + '",' + #13#10 +
                 '  "appid": "1e3c23c2-2a1c-4e3d-abf0-069162e1edf0",' + #13#10 +
                 '  "needsNetwork": true,' + #13#10 +
                 '  "needsGpu": true' + #13#10 +
                 '}';
  VersionInfoFile := ExpandConstant('{app}\version.json');
  ForceDirectories(ExpandConstant('{app}'));
  SaveStringToFile(VersionInfoFile, VersionInfo, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    WriteVersionInfoFile;
  end;
end;