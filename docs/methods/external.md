# Planned Methods

Four methods of the paper are large research codebases with old dependencies: MatchXML, UniDEC,
HiLL and RADAr. They need their own environments, and their training scripts train and predict in
one run, without a saved model. They are planned for a later version of Shelver, which will run
them out of process, in an environment of their own, behind the same interface.

| Method | Original code | Licence |
|---|---|---|
| MatchXML | https://github.com/huiyegit/MatchXML | none given |
| UniDEC | https://github.com/the-catalyst/UniDEC | MIT in the README, no licence file |
| HiLL | https://github.com/Rooooyy/HILL | MIT |
| RADAr | https://github.com/yousef-younes/RADAr | none given |

## Findings of the Paper

HiLL was the best method on MultiEURLEX and PubMed in single-seed runs, and needed 18.5 GPU hours to
train on PubMed. RADAr and UniDEC fell significantly below the flat baseline on the four large
taxonomies, while UniDEC was significantly above it in macro F1 there: it trades frequent nodes for
rare ones.
