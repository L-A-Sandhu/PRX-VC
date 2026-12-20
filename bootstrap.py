"""Download and verify the versioned PRX-VC data and checkpoint bundles."""
from pathlib import Path
import hashlib,json,shutil,subprocess,tarfile,tempfile,urllib.request
ROOT=Path(__file__).resolve().parent
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()
def ensure_artifacts(root=ROOT):
    root=Path(root)
    manifest=root/"release_artifacts.json"
    if not manifest.exists():
        if all((root/"checkpoints"/r/"vcmg.pt").is_file() and (root/"data"/r/"X_test.npy").is_file() for r in ("TEN","CENT","SE")):
            return
        raise FileNotFoundError("The release artifact manifest is required to restore data and checkpoints.")
    info=json.loads(manifest.read_text())
    missing=[f for f in info["files"] if not (root/f["path"]).is_file() or (root/f["path"]).stat().st_size!=f["bytes"] or sha256(root/f["path"])!=f["sha256"]]
    if not missing:
        return
    print("Restoring PRX-VC data and checkpoints",flush=True)
    with tempfile.TemporaryDirectory(prefix="prx-vc-") as temporary:
        temporary=Path(temporary)
        for asset in info["assets"]:
            path=temporary/asset["name"]
            url="https://github.com/"+info["repository"]+"/releases/download/"+info["tag"]+"/"+asset["name"]
            if shutil.which("gh"):
                subprocess.run(["gh","release","download",info["tag"],"--repo",info["repository"],"--pattern",asset["name"],"--dir",str(temporary)],check=True)
            else:
                with urllib.request.urlopen(url,timeout=30) as source,path.open("wb") as output:
                    shutil.copyfileobj(source,output)
            if path.stat().st_size!=asset["bytes"] or sha256(path)!=asset["sha256"]:
                raise ValueError("Release archive checksum mismatch")
            with tarfile.open(path,"r:gz") as archive:
                for member in archive:
                    relative=Path(member.name)
                    if not member.isfile() or relative.is_absolute() or ".." in relative.parts:
                        if member.isdir():
                            continue
                        raise ValueError("Unsafe release archive entry")
                    if relative.parts[0] not in ("checkpoints","data"):
                        raise ValueError("Unexpected artifact directory")
                    target=root/relative
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(member) as source,target.open("wb") as output:
                        shutil.copyfileobj(source,output)
    for entry in info["files"]:
        path=root/entry["path"]
        if not path.is_file() or path.stat().st_size!=entry["bytes"] or sha256(path)!=entry["sha256"]:
            raise ValueError("Artifact verification failed for "+entry["path"])
if __name__=="__main__":
    ensure_artifacts()
