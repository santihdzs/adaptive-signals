# paper conventions

Shared across languages. Read this before adding to the document.

## structure
- `main.tex` is the entry point. It `\input`s preamble, sections, and appendices in order.
- New sections go in `sections/`. A new section MUST be added to `main.tex` as `\input{sections/<Name>}` or it will not compile in. Creating the file is not enough.
- Figures go in `figures/`, referenced by filename only (`\includegraphics{plot.png}`), since `\graphicspath` already points there.
- Notebook-generated tables go in `tables/`, and are pulled in with `\input{tables/<name>}`.

## figures
- Multi-panel figures (subplots) place legends BELOW each panel: `loc="upper center"`, `bbox_to_anchor` set below the axis, `ncol=1`.
- Never use in-axes legends on multi-panel figures. On log-log axes the corners are never empty, so an in-axes legend occludes the curves.
