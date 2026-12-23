"""Builds the 3D assembly page from src/ and data.json (data.json: python assembly13.py export).

    python assembly/build_site.py <folder of three (npm package)> <esbuild executable>

Writes  Duck13_assembly.html   one file, works offline by double click
        site/                  the same page for a web host: index.html + data.json, three.js from jsDelivr
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
three, esbuild = sys.argv[1:3]
ver = json.load(open(os.path.join(three, "package.json")))["version"]
page = open(os.path.join(HERE, "src", "page.html"), encoding="utf-8").read()
js = os.path.join(HERE, "src", "app.js")
data = open(os.path.join(HERE, "data.json"), encoding="utf-8").read().replace("</", "<\\/")


def bundle(*a):
    r = subprocess.run([esbuild, js, "--bundle", "--minify", "--format=esm", "--target=es2022", "--charset=utf8", *a], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        raise SystemExit(r.stderr)
    return r.stdout.replace("</script", "<\\/script")


one = bundle(f"--alias:three/addons={three}/examples/jsm", f"--alias:three={three}/build/three.module.js")
open(os.path.join(HERE, "Duck13_assembly.html"), "w", encoding="utf-8", newline="\n").write(
    page.replace("<!--SCRIPT-->", f"<script>window.DUCK={data}</script>\n<script type=\"module\">{one}</script>"))
site = os.path.join(HERE, "site")
os.makedirs(site, exist_ok=True)
cdn = f"https://cdn.jsdelivr.net/npm/three@{ver}/"
imp = json.dumps({"imports": {"three": cdn + "build/three.module.min.js", "three/addons/": cdn + "examples/jsm/"}})
src = open(js, encoding="utf-8").read()
open(os.path.join(site, "index.html"), "w", encoding="utf-8", newline="\n").write(
    page.replace("<!--SCRIPT-->", f"<script type=\"importmap\">{imp}</script>\n<script type=\"module\">\n{src}</script>"))
shutil.copy(os.path.join(HERE, "data.json"), site)
for f in ("Duck13_assembly.html", "site/index.html", "site/data.json"):
    print(f, round(os.path.getsize(os.path.join(HERE, f)) / 1e6, 2), "MB")
