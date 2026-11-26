# sadly, LSP servers are goofy

This projects needs go to definition and so we have to have go to definition. its oof to roll this yourself so we are gonna use LSP servers

but LSP servers are fickle mistresses so we have to have custom code for each.

protos are in `base.py`. everything else is language specific implementations of protos.

# c

uses the `clangd` executable from LLVM. Run `clangd --version` to check that it is on your PATH. If the checkout has no compilation database, the provider adds the repository root to the include path.

# python
uses the `pylsp` executable from `python-lsp-server`. Install it with `uv tool install python-lsp-server` if it is missing from your PATH.


