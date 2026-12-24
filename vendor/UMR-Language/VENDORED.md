# UMR 1.0 in MechProver

MechProver bundles the [UMR-Language source at commit 90c09c65](https://github.com/SrCO3/UMR-Language/tree/90c09c65b1d5f62028e62a572819aa0a0fb1e2b6), the revision pinned in `scripts/bootstrap/refs.tsv`. The source, examples, catalogue, documentation and attribution files are unchanged. The snapshot excludes the upstream `paper/` directory and repository ignore file.

Sirui Shao, Haichuan Tan and UMR contributors. [UMR 1.0 named-reaction data and programs](https://github.com/SrCO3/UMR-Language/tree/v1.0.0/named-reactions). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See `NOTICE.md` for the data credits and `LICENSE` for the MIT software license.

From the MechProver repository root with the project installed, run these checks without a GPU, private dataset or model key.

```sh
python -m umr vendor/UMR-Language/examples/paper-1.0/substitution.umr
python vendor/UMR-Language/named_reactions.py --check-all
```

`python -m umr` executes a native UMR file. The `umr` command runs MechProver's interactive tool. The project wheel includes the language runtime and its resources. The examples and catalogue are in the source distribution. Only the optional drawing feature requires PySide6.
