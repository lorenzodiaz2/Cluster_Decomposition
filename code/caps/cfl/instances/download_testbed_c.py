"""
Scarica ed estrae il Test Bed C (Guastaroba G., Speranza M.G., "Kernel search for the capacitated facility location
problem", Journal of Heuristics 18(6), 877-917, 2012, doi:10.1007/s10732-012-9212-8): 150 istanze del CFL
(multi-source), 30 per ciascuna delle classi 800x4400, 1000x1000, 1000x4000, 1200x3000, 2000x2000 (facility x clienti),
nel formato TBED1 (costi per unità di domanda).

Fonte: https://or-brescia.unibs.it/instances/instances_clfp (una cartella Google Drive per classe, con un archivio RAR).
I file restano fuori da git (workflow/specs/literature-instances.md, decisioni L4 e L8).

Uso (da code/):
    python caps/cfl/instances/download_testbed_c.py                 # in caps/cfl/instances/MS/TestBedC/
    python caps/cfl/instances/download_testbed_c.py --dest CARTELLA
Le classi già estratte (30 file .plc) si saltano. Per estrarre i RAR serve uno tra bsdtar (pacchetto libarchive-tools;
su Windows è il tar di sistema), unrar o 7z. Su una macchina senza nessuno dei tre (e senza permessi di
amministratore) si usano archivi C-<classe>.tar.gz preparati altrove con le stesse istanze, estratti da Python:
    python caps/cfl/instances/download_testbed_c.py --archives CARTELLA_CON_I_TAR_GZ
"""
import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

# cartelle Google Drive della pagina di OR-Brescia (lette il 10/12/2026)
FOLDERS = {
    "800_4400": "1a5a_6DIuj4cOn4W4R-TmlFqH1U0ImSpu",
    "1000_1000": "1eHjmuTC6i-z69TSuHx6HAa5xzQZfiX8f",
    "1000_4000": "1LJAED2f90Mnv7lZMVGAkyXs-O13oTuUr",
    "1200_3000": "11RMRG-_-7rvmccnocQzF_XXIbxpQtC2C",
    "2000_2000": "1uhvk6yHqS8H4M7VfFpSUpFrMcCpATURJ",
}
FILES_PER_CLASS = 30
DEFAULT_DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "MS", "TestBedC")
USER_AGENT = "Mozilla/5.0 (dataset download script)"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def folder_files(folder_id: str) -> list[tuple[str, str, str | None]]:
    """(nome, id del file, resourcekey) dei file di una cartella pubblica di Google Drive."""
    page = _get(f"https://drive.google.com/embeddedfolderview?id={folder_id}").decode("utf-8", "replace")
    links = re.findall(r'href="https://drive\.google\.com/file/d/([A-Za-z0-9_-]+)/view\?([^"]*)"', page)
    names = re.findall(r'flip-entry-title">([^<]+)<', page)
    if not links or len(links) != len(names):
        raise RuntimeError(f"cartella {folder_id}: elenco dei file non riconosciuto (pagina cambiata?)")
    files = []
    for (file_id, query), name in zip(links, names):
        key = re.search(r"resourcekey=([A-Za-z0-9_-]+)", html.unescape(query))
        files.append((html.unescape(name).strip(), file_id, key.group(1) if key else None))
    return files


def download_file(file_id: str, resource_key: str | None, target: str) -> None:
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    if resource_key:
        url += f"&resourcekey={resource_key}"
    data = _get(url)
    if not data.startswith(b"Rar!"):
        raise RuntimeError(f"il file {file_id} non è un archivio RAR (Google Drive ha risposto con una pagina: "
                           f"scaricarlo a mano dalla pagina di OR-Brescia e rilanciare con --archives)")
    with open(target, "wb") as f:
        f.write(data)


def _extractor() -> list[str]:
    for name, args in (("bsdtar", ["-xf", "{archive}", "-C", "{dest}"]),
                       ("unrar", ["x", "-o+", "{archive}", "{dest}" + os.sep]),
                       ("7z", ["x", "-y", "-o{dest}", "{archive}"])):
        path = shutil.which(name)
        if path:
            return [path] + args
    if sys.platform == "win32":                      # il tar di Windows è bsdtar e legge i RAR
        system_tar = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "tar.exe")
        if os.path.isfile(system_tar):
            return [system_tar, "-xf", "{archive}", "-C", "{dest}"]
    raise RuntimeError("serve bsdtar (libarchive-tools), unrar o 7z per estrarre gli archivi RAR")


def extract(archive: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    if archive.endswith(".tar.gz"):
        # archivi ricompressi da chi ha estratto i RAR su un'altra macchina (senza bsdtar, unrar o 7z): li estrae Python
        with tarfile.open(archive, "r:gz") as tar:
            try:
                tar.extractall(dest, filter="data")     # estrazione sicura (Python >= 3.12 e versioni aggiornate)
            except TypeError:
                tar.extractall(dest)
    else:
        command = [part.replace("{archive}", archive).replace("{dest}", dest) for part in _extractor()]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    # se l'archivio contiene sottocartelle, i file .plc si portano nella cartella della classe
    for root, _, files in os.walk(dest):
        if os.path.abspath(root) == os.path.abspath(dest):
            continue
        for f in files:
            if f.endswith(".plc"):
                shutil.move(os.path.join(root, f), os.path.join(dest, f))


def plc_files(class_dir: str) -> list[str]:
    if not os.path.isdir(class_dir):
        return []
    return sorted(f for f in os.listdir(class_dir) if f.endswith(".plc"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Scarica ed estrae il Test Bed C (Guastaroba & Speranza 2012)")
    parser.add_argument("--dest", default=DEFAULT_DEST, help="cartella di destinazione (una sottocartella per classe)")
    parser.add_argument("--archives", default=None,
                        help="cartella con gli archivi già scaricati a mano (C-<classe>.rar): si estraggono soltanto")
    parser.add_argument("--classes", nargs="*", default=list(FOLDERS), help="classi da scaricare (default: tutte)")
    args = parser.parse_args()

    for cls in args.classes:
        class_dir = os.path.join(args.dest, cls)
        if len(plc_files(class_dir)) == FILES_PER_CLASS:
            print(f"{cls}: già presente, saltata")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            if args.archives:
                candidates = [f for f in os.listdir(args.archives)
                              if f.endswith((".rar", ".tar.gz")) and cls.replace("_", "-") in f]
                if len(candidates) != 1:
                    raise RuntimeError(f"{cls}: atteso un archivio .rar o .tar.gz in {args.archives}, trovati {candidates}")
                archive = os.path.join(args.archives, candidates[0])
            else:
                files = folder_files(FOLDERS[cls])
                if len(files) != 1:
                    raise RuntimeError(f"{cls}: attesa una sola voce nella cartella, trovate {[f[0] for f in files]}")
                name, file_id, key = files[0]
                archive = os.path.join(tmp, name)
                print(f"{cls}: scarico {name}...", flush=True)
                download_file(file_id, key, archive)
            extract(archive, class_dir)
        found = plc_files(class_dir)
        if len(found) != FILES_PER_CLASS:
            raise RuntimeError(f"{cls}: estratti {len(found)} file .plc invece di {FILES_PER_CLASS}")
        print(f"{cls}: {len(found)} istanze in {class_dir}", flush=True)


if __name__ == "__main__":
    main()
