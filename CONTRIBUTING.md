# Contributing to Awesome Golang.AI

For a new resource in an existing category, edit only [README.md](README.md#contents).
For a correction, edit the affected text or link and explain why it changed. You can skip unrelated sections of the pull request template.

## What belongs here

Choose resources that directly help developers build AI applications or machine learning systems in Go.

- Go libraries, frameworks, tools, and applications that implement or demonstrate an AI workflow.
- Services and cross-language projects with a working Go client, binding, or documented Go example. Link to that integration in your pull request.
- Numerical and data processing libraries with a clear use in model training, inference, or data preparation.
- Books, tutorials, and examples that teach AI or machine learning with Go code.

Leave out general benchmarks, standalone datasets, promotional pages, and tools without a concrete Go use case. There is no minimum star count, project age, or release frequency.

Keep archived or historical projects when they still teach a useful technique. Note their status and explain what readers can learn from them. If a deprecated project has an official replacement, list the replacement instead and mention how to migrate from the old project.

## Add an entry

1. Search the list for the project name, repository, and Go module path. List a resource once, in the section where readers are most likely to look for it.
2. Use a direct link to the upstream project, package, or relevant subdirectory.
3. Write each entry on one line as `**[Name](URL)** — Short description.` Leave a blank line between entries. Sort entries within the section by displayed name, ignoring case and keeping punctuation.
4. Write in English and aim for 10–25 words. Describe what the resource does. Mention essential native libraries, model files, sign-in requirements, or deprecation where relevant. Distinguish official SDKs from community clients in the description. Avoid sales language and unsupported performance claims.

For example, this existing entry explains both the use case and the dependencies.

```markdown
**[go-face](https://github.com/Kagami/go-face)** — Detects and recognizes faces in Go using dlib, libjpeg, and three separately downloaded model files.
```

The only label is `Archived`. Place it after the link when the upstream repository is marked as archived. For other historical projects, explain their status in the description.

```markdown
**[orra](https://github.com/orra-dev/orra)** `Archived` — Go workflow engine that shows how agents recover from failed steps across services.
```

For distinct projects that share a name, use `owner/repository`, as with `fxsjy/gonn` and `sausheong/gonn`. A CLI and a client library for the same service can have separate entries. A link to a usage example can go in the description.

## Before opening a pull request

- Preview your changes. Check that each entry matches the example and appears in alphabetical order.
- Open each new or changed link and confirm it leads to the intended resource or section, even after a redirect. If a request times out or access is restricted, check again before reporting the link as broken.
- For a new resource, explain how Go developers can use it. If a similar resource is already listed, explain what makes this one distinct.
- If you add, rename, move, or remove a category, update [Contents](README.md#contents) and the [Chinese navigation](README-zh.md#资源分类). Bold the top-level category links in both lists. Check that the order and nesting match and that each link opens the correct section. Keep resource descriptions in English only.
- For each top-level resource section, keep the `↑ Back to top` link after the last entry. Separate adjacent top-level resource sections with `---`.
