#!/usr/bin/env python3
"""Generate audit/chilldkg_vectors.h from the ChillDKG reference vector files.

The ChillDKG draft BIP (BlockstreamResearch/bip-frost-dkg, "ChillDKG:
Distributed Key Generation for FROST", Status: Draft, Version 0.3.0-dev,
Requires: 445) ships its test vectors as JSON files under vectors/. This
script embeds every file VERBATIM (as an array of line literals, so no single
string literal exceeds compiler limits) together with its byte length and
SHA-256. audit/test_chilldkg_vectors.cpp re-hashes the embedded bytes at run
time, so the embedded copy cannot drift from the pinned upstream files.

Usage:
    python3 ci/gen_chilldkg_vectors.py <bip-frost-dkg checkout or snapshot dir> \
        [--commit <sha>] [--out audit/chilldkg_vectors.h]

The snapshot directory must contain vectors/*.json; the commit is read from
UPSTREAM_COMMIT in that directory when --commit is not given. The output is
deterministic: the same input bytes always produce the same header.

License of the embedded vectors: MIT OR CC0-1.0 (vectors/COPYING upstream).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

UPSTREAM_REPO = "https://github.com/BlockstreamResearch/bip-frost-dkg"
SPEC_VERSION = "0.3.0-dev"

# (C identifier stem, upstream file name). Order is the order the test runs.
FILES = [
    ("hostpubkey_gen", "hostpubkey_gen_vectors.json"),
    ("params_hash", "params_hash_vectors.json"),
    ("participant_step1", "participant_step1_vectors.json"),
    ("participant_step2", "participant_step2_vectors.json"),
    ("participant_finalize", "participant_finalize_vectors.json"),
    ("participant_investigate", "participant_investigate_vectors.json"),
    ("coordinator_step1", "coordinator_step1_vectors.json"),
    ("coordinator_finalize", "coordinator_finalize_vectors.json"),
    ("coordinator_investigate", "coordinator_investigate_vectors.json"),
    ("recover", "recover_vectors.json"),
    ("recovery_ack_sign", "participant_recovery_ack_sign_vectors.json"),
    ("recovery_acks_verify", "participant_recovery_acks_verify_vectors.json"),
]


def c_literal(line: str) -> str:
    out = []
    for ch in line:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "?":
            out.append("\\?")  # never form a trigraph
        elif 0x20 <= ord(ch) < 0x7F:
            out.append(ch)
        else:
            raise ValueError("unexpected byte 0x%02x in vector file" % ord(ch))
    return '"' + "".join(out) + '"'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("snapshot", help="bip-frost-dkg checkout / snapshot directory")
    ap.add_argument("--commit", default=None, help="upstream commit of the snapshot")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "audit",
                                                  "chilldkg_vectors.h"))
    args = ap.parse_args()

    commit = args.commit
    if commit is None:
        with open(os.path.join(args.snapshot, "UPSTREAM_COMMIT"), encoding="ascii") as f:
            commit = f.read().strip()
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        print("error: commit must be a 40-hex-digit sha, got %r" % commit, file=sys.stderr)
        return 1

    parts = []
    parts.append("// ============================================================================\n")
    parts.append("// ChillDKG reference test vectors -- GENERATED, DO NOT EDIT\n")
    parts.append("// ============================================================================\n")
    parts.append("// Generator : ci/gen_chilldkg_vectors.py (deterministic)\n")
    parts.append("// Spec      : ChillDKG: Distributed Key Generation for FROST, Status DRAFT,\n")
    parts.append("//             Version %s, Requires: 445\n" % SPEC_VERSION)
    parts.append("// Repository: %s\n" % UPSTREAM_REPO)
    parts.append("// Commit    : %s\n" % commit)
    parts.append("// License   : vectors MIT OR CC0-1.0 (vectors/COPYING upstream)\n")
    parts.append("// Files (path, bytes, sha256 of the exact bytes embedded below):\n")
    blobs = []
    for stem, name in FILES:
        path = os.path.join(args.snapshot, "vectors", name)
        with open(path, "rb") as f:
            data = f.read()
        text = data.decode("ascii")
        digest = hashlib.sha256(data).hexdigest()
        parts.append("//   vectors/%-46s %7d  %s\n" % (name, len(data), digest))
        blobs.append((stem, name, text, digest, len(data)))
    parts.append("// ============================================================================\n")
    parts.append("#ifndef UFSECP_AUDIT_CHILLDKG_VECTORS_H\n")
    parts.append("#define UFSECP_AUDIT_CHILLDKG_VECTORS_H\n\n")
    parts.append("#include <cstddef>\n\n")
    parts.append("namespace chilldkg_vectors {\n\n")
    parts.append('inline constexpr const char* kUpstreamRepo = "%s";\n' % UPSTREAM_REPO)
    parts.append('inline constexpr const char* kUpstreamCommit = "%s";\n' % commit)
    parts.append('inline constexpr const char* kSpecVersion = "%s";\n\n' % SPEC_VERSION)
    for stem, name, text, digest, size in blobs:
        lines = text.splitlines(keepends=True)
        parts.append("// vectors/%s (verbatim; %d bytes; sha256 %s)\n" % (name, size, digest))
        parts.append("inline const char* const k_%s_lines[] = {\n" % stem)
        for line in lines:
            parts.append("    %s,\n" % c_literal(line))
        parts.append("};\n")
        parts.append('inline constexpr const char* k_%s_path = "vectors/%s";\n' % (stem, name))
        parts.append('inline constexpr const char* k_%s_sha256 = "%s";\n' % (stem, digest))
        parts.append("inline constexpr std::size_t k_%s_size = %d;\n" % (stem, size))
        parts.append("inline constexpr std::size_t k_%s_line_count = sizeof(k_%s_lines) / "
                     "sizeof(k_%s_lines[0]);\n\n" % (stem, stem, stem))
    parts.append("} // namespace chilldkg_vectors\n\n")
    parts.append("#endif // UFSECP_AUDIT_CHILLDKG_VECTORS_H\n")

    out = "".join(parts)
    with open(args.out, "w", encoding="ascii", newline="\n") as f:
        f.write(out)
    print("wrote %s (%d files, %d bytes)" % (os.path.normpath(args.out), len(blobs), len(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
