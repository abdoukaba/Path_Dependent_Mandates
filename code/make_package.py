"""Assemble the submission archive dist/<NAME>.zip with a SHA-256 manifest.

usage: python -I make_package.py BUILD_DIR
BUILD_DIR must contain the compiled main.pdf, supplement.pdf and cover_letter.pdf."""
import hashlib
import os
import sys
import zipfile

VERSION = '1.5.0'
NAME = 'sifin-path-dependent-mandates-v%s' % VERSION
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 16), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    build = sys.argv[1]
    files = []
    for pdf, arc in (('main.pdf', 'Path_Dependent_Mandates_SIFIN.pdf'), ('supplement.pdf', 'Path_Dependent_Mandates_SIFIN_supplement.pdf'),
                     ('cover_letter.pdf', 'Path_Dependent_Mandates_SIFIN_cover_letter.pdf')):
        p = os.path.join(build, pdf)
        if not os.path.exists(p):
            raise SystemExit('missing ' + p)
        files.append((p, arc))
    for sub, exts in (('paper', ('.tex', '.bib')), ('paper/figures', ('.pdf',)), ('code', ('.py',)),
                      ('results', ('.json', '.log'))):
        d = os.path.join(ROOT, sub)
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if os.path.isfile(p) and fn.endswith(exts):
                files.append((p, '%s/%s' % (sub, fn)))
    files.append((os.path.join(ROOT, 'results', 'rev_policy_path.npz'), 'results/rev_policy_path.npz'))
    for fn in ('README.md',):
        files.append((os.path.join(ROOT, fn), fn))
    os.makedirs(os.path.join(ROOT, 'dist'), exist_ok=True)
    manifest = ['%s  %s' % (sha(p), arc) for p, arc in files]
    out = os.path.join(ROOT, 'dist', NAME + '.zip')
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for p, arc in files:
            z.write(p, '%s/%s' % (NAME, arc))
        z.writestr('%s/MANIFEST.sha256' % NAME, '\n'.join(manifest) + '\n')
    print('wrote %s with %d files' % (out, len(files) + 1))


if __name__ == '__main__':
    main()
