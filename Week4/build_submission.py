import argparse
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def run_script(path):
    subprocess.run([sys.executable, str(path)], cwd=ROOT, check=True)


def update_url(url):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or not parsed.hostname.endswith(".streamlit.app"):
        raise ValueError("Use the deployed HTTPS URL ending in .streamlit.app")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("The application URL must not contain credentials, queries or fragments")
    config_path = HERE / "deployment.json"
    config = json.loads(config_path.read_text())
    config["public_url"] = url
    config["status"] = "awaiting_public_verification"
    for name in ["anonymous_access_verified", "different_device_and_network_verified", "prediction_verified", "shap_verified", "batch_csv_verified"]:
        config[name] = False
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    (HERE / "Team19_Week4_App_URL.txt").write_text(url + "\n")


def refresh_evidence():
    import nbformat
    from nbclient import NotebookClient

    run_script(HERE / "analysis/generate_evidence.py")
    path = HERE / "analysis/Team19_Week4_Evidence.ipynb"
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=180, resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(notebook, path)


def export_slides():
    if platform.system() != "Darwin":
        raise RuntimeError("Export the PPTX to PDF with PowerPoint or LibreOffice on this system")
    script = '''on run argv
    set sourceFile to POSIX file (item 1 of argv)
    set targetFile to POSIX file (item 2 of argv)
    tell application "Keynote"
        set presentationDocument to open sourceFile
        export presentationDocument to targetFile as PDF
        close presentationDocument saving no
    end tell
end run'''
    subprocess.run(["osascript", "-", str(HERE / "Team19_Week4_Slides.pptx"), str(HERE / "Team19_Week4_Slides.pdf")], input=script, text=True, check=True, timeout=120)


def bundle():
    files = {
        "Team19_Week4_TechnicalReport.pdf": HERE / "Team19_Week4_TechnicalReport.pdf",
        "Team19_Week4_Slides.pdf": HERE / "Team19_Week4_Slides.pdf",
        "Team19_Week4_Slides.pptx": HERE / "Team19_Week4_Slides.pptx",
        "Team19_Week4_App_URL.txt": HERE / "Team19_Week4_App_URL.txt",
        "demo_backup.html": HERE / "Alibek/demo_backup.html",
        "Team19_Presentation_Notes.md": HERE / "presentation/speaker_notes.md",
        "Team19_Week4_Submission.txt": HERE / "Team19_Week4_Submission.txt",
    }
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    target = HERE / "Team19_Week4_Submission.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
    print(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-url")
    parser.add_argument("--refresh-evidence", action="store_true")
    parser.add_argument("--bundle-only", action="store_true")
    args = parser.parse_args()
    if args.app_url:
        update_url(args.app_url)
    if not args.bundle_only:
        if args.refresh_evidence:
            refresh_evidence()
        run_script(HERE / "report/build_report.py")
        run_script(HERE / "presentation/build_slides.py")
        export_slides()
    bundle()


if __name__ == "__main__":
    main()
