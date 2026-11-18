import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";
import {parse, TYPE} from "@formatjs/icu-messageformat-parser";

function flatten(catalogue) {
  const entries = new Map();
  function visit(value, path, depth) {
    if (depth > 15) throw new Error("Catalogue nesting exceeds 15 levels");
    if (typeof value === "string") {
      if (value.length > 8000) throw new Error("A message exceeds 8000 characters");
      entries.set(path, value);
      return;
    }
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
      throw new Error("Catalogue leaves must be strings");
    }
    for (const [key, child] of Object.entries(value)) {
      const token = key.replaceAll("~", "~0").replaceAll("/", "~1");
      visit(child, path + "/" + token, depth + 1);
    }
  }
  if (!catalogue || typeof catalogue !== "object" || Array.isArray(catalogue)) {
    throw new Error("A catalogue must be a JSON object");
  }
  visit(catalogue, "", 0);
  if (entries.size > 1500) throw new Error("A catalogue exceeds 1500 messages");
  return entries;
}

function describe(message) {
  const argumentsUsed = new Map();
  const tags = new Set();
  const selectors = new Map();
  function visit(nodes) {
    for (const node of nodes) {
      if ([TYPE.argument, TYPE.number, TYPE.date, TYPE.time, TYPE.select, TYPE.plural].includes(node.type)) {
        if (!argumentsUsed.has(node.value)) argumentsUsed.set(node.value, new Set());
        argumentsUsed.get(node.value).add(node.type);
      }
      if (node.type === TYPE.tag) {
        tags.add(node.value);
        visit(node.children);
      }
      if (node.type === TYPE.select || node.type === TYPE.plural) {
        const key = JSON.stringify([node.value, node.type, node.pluralType || ""]);
        if (!selectors.has(key)) selectors.set(key, new Set());
        const labels = Object.keys(node.options).filter(label => node.type === TYPE.select || label.startsWith("=")).sort();
        selectors.get(key).add(JSON.stringify([node.offset || 0, labels]));
        for (const option of Object.values(node.options)) visit(option.value);
      }
    }
  }
  visit(parse(message, {captureLocation: true, requiresOtherClause: true}));
  return {argumentsUsed, tags, selectors};
}

function sameSet(left, right) {
  return left.size === right.size && [...left].every(value => right.has(value));
}

export function reviewCatalogues(source, target) {
  const before = flatten(source);
  const after = flatten(target);
  const findings = [];
  const add = (code, path, severity, details = {}) => findings.push({code, path, severity, ...details});
  function syntax(message, path, side) {
    try {
      return describe(message);
    } catch (error) {
      add(side + "-syntax", path, "error", {
        message: error.message,
        location: error.location?.start || null,
      });
      return null;
    }
  }
  for (const [path, original] of before) {
    const sourceAst = syntax(original, path, "source");
    if (!after.has(path)) {
      add("missing-key", path, "error");
      continue;
    }
    const translated = after.get(path);
    const targetAst = syntax(translated, path, "target");
    if (!translated.trim() && original.trim()) {
      add("empty-translation", path, "error");
      continue;
    }
    if (!sourceAst || !targetAst) continue;
    const missing = [...sourceAst.argumentsUsed.keys()].filter(name => !targetAst.argumentsUsed.has(name)).sort();
    const added = [...targetAst.argumentsUsed.keys()].filter(name => !sourceAst.argumentsUsed.has(name)).sort();
    if (missing.length || added.length) add("argument-mismatch", path, "error", {missing, added});
    for (const [name, kinds] of sourceAst.argumentsUsed) {
      const translatedKinds = targetAst.argumentsUsed.get(name);
      if (translatedKinds && !sameSet(kinds, translatedKinds)) {
        add("argument-kind-changed", path, "review", {argument: name});
      }
    }
    if (!sameSet(sourceAst.tags, targetAst.tags)) {
      add("rich-text-tags-changed", path, "review", {source: [...sourceAst.tags].sort(), target: [...targetAst.tags].sort()});
    }
    for (const [selector, values] of sourceAst.selectors) {
      const targetValues = targetAst.selectors.get(selector);
      if (targetValues && !sameSet(values, targetValues)) {
        add("selector-semantics-changed", path, "review", {selector: JSON.parse(selector)});
      }
    }
  }
  for (const [path, message] of after) {
    if (!before.has(path)) {
      add("extra-key", path, "review");
      syntax(message, path, "target");
    }
  }
  findings.sort((a, b) => a.path.localeCompare(b.path, "en") || a.code.localeCompare(b.code, "en"));
  return {count: findings.length, errors: findings.filter(item => item.severity === "error").length,
    findings: findings.slice(0, 80), truncated: findings.length > 80};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const input = JSON.parse(readFileSync(0, "utf8"));
    process.stdout.write(JSON.stringify(reviewCatalogues(input.source, input.target)));
  } catch (error) {
    process.stderr.write(error.message + "\n");
    process.exitCode = 1;
  }
}
