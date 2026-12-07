"use strict";

const $ = id => document.getElementById(id);
const history = [];
let currentModel, pending = [], controller, attaching = false, shared = false, serverKey = "", available = [];
const accepted = ["image/png", "image/jpeg", "image/webp"];

function status(text) { $("status").textContent = text; }
function controls() {
  $("send").disabled = !currentModel || !!controller || attaching;
  $("reset").disabled = !!controller || attaching;
  $("attach").disabled = !!controller || attaching;
  $("stop").hidden = !controller;
  $("model-select").disabled = !!controller || attaching;
  $("sign-out").disabled = !!controller || attaching;
  $("refresh-models").disabled = !!controller || attaching;
}
function message(role, text, urls = []) {
  $("welcome").hidden = true;
  const element = document.createElement("article");
  element.className = "message " + role;
  const label = document.createElement("span");
  label.className = "label";
  label.textContent = role === "user" ? "You" : "Infernik";
  const body = document.createElement("p");
  body.textContent = text;
  element.append(label, body);
  for (const url of urls) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = "Your attached image";
    element.append(img);
  }
  $("messages").append(element);
  return {element, body};
}
function displayAttachments() {
  $("attachments").replaceChildren(...pending.map((item, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = item.name + " ×";
    button.setAttribute("aria-label", "Remove " + item.name);
    button.onclick = () => { pending.splice(index, 1); displayAttachments(); };
    return button;
  }));
}
function asDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}
async function receive(response, onText) {
  if (!response.ok) throw new Error((await response.json()).error.message);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", usage;
  try {
    for (;;) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) {
        if (!frame.startsWith("data: ")) continue;
        const data = frame.slice(6);
        if (data === "[DONE]") return usage;
        const chunk = JSON.parse(data);
        if (chunk.error) throw new Error(chunk.error.message);
        if (chunk.usage) usage = chunk.usage;
        const text = chunk.choices?.[0]?.delta?.content;
        if (text) onText(text);
      }
      if (done) throw new Error("The connection closed before generation finished.");
    }
  } finally { await reader.cancel().catch(() => {}); }
}
$("attach").onclick = () => $("image").click();
$("image").onchange = async () => {
  attaching = true;
  controls();
  try {
    const used = history.flatMap(m => m.content).filter(p => p.type === "image_url").length;
    for (const file of $("image").files) {
      if (used + pending.length >= 4) throw new Error("This conversation already has four images. Start a new chat to add more.");
      if (!accepted.includes(file.type) || file.size > 6 * 1024 * 1024) {
        throw new Error("Use PNG, JPEG, or WebP images up to 6 MiB.");
      }
      pending.push({name: file.name, url: await asDataUrl(file)});
    }
    status("Images ready.");
  } catch (error) { status(error.message); }
  finally {
    $("image").value = "";
    attaching = false;
    displayAttachments();
    controls();
  }
};
function resetConversation() {
  history.length = 0;
  pending = [];
  $("prompt").value = "";
  displayAttachments();
  document.querySelectorAll(".message").forEach(item => item.remove());
  $("welcome").hidden = false;
  status("New chat.");
  $("prompt").focus();
}
$("reset").onclick = resetConversation;
$("stop").onclick = () => controller?.abort();
$("prompt").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("send").disabled) $("composer").requestSubmit();
  }
};
$("composer").onsubmit = async event => {
  event.preventDefault();
  if ($("send").disabled) return;
  const prompt = $("prompt").value.trim();
  if (!prompt && !pending.length) return;
  const attachments = pending;
  const parts = attachments.map(item => ({type: "image_url", image_url: {url: item.url}}));
  if (prompt) parts.push({type: "text", text: prompt});
  history.push({role: "user", content: parts});
  const user = message("user", prompt, attachments.map(item => item.url));
  const reply = message("assistant", "Waiting for the model…");
  $("prompt").value = "";
  pending = [];
  displayAttachments();
  controller = new AbortController();
  controls();
  status("Generating…");
  const start = performance.now();
  let text = "";
  try {
    const headers = {"Content-Type": "application/json"};
    if (shared && serverKey) headers.Authorization = "Bearer " + serverKey;
    const response = await fetch("/v1/chat/completions", {
      method: "POST", headers, signal: controller.signal,
      body: JSON.stringify({model: currentModel.id, messages: history, stream: true,
        stream_options: {include_usage: true}, max_tokens: Number($("tokens").value)})
    });
    const counts = await receive(response, fragment => {
      text += fragment;
      reply.body.textContent = text;
      window.scrollTo(0, document.body.scrollHeight);
    });
    if (!text) reply.body.textContent = "(No text returned)";
    status(counts ? counts.completion_tokens + " output tokens · " + ((performance.now()-start)/1000).toFixed(1) + " s" : "Done.");
  } catch (error) {
    status(error.name === "AbortError" ? "Generation stopped." : error.message);
    if (!text) {
      user.element.remove();
      reply.element.remove();
      history.pop();
      if (!history.length) $("welcome").hidden = false;
      $("prompt").value = prompt;
      pending = attachments;
      displayAttachments();
    }
  } finally {
    if (text) history.push({role: "assistant", content: text});
    controller = null;
    controls();
    $("prompt").focus();
  }
};
function setModel(model) {
  currentModel = model;
  if (!currentModel) {
    $("model").textContent = shared ? "Infernik Server" : "Settings only";
    $("reset").hidden = shared && !serverKey;
    $("composer").hidden = true;
    controls();
    return;
  }
  $("composer").hidden = false;
  $("reset").hidden = false;
  $("model").textContent = currentModel.id + (currentModel.task === "vision" ? " · Vision" : " · Text");
  $("attach").hidden = currentModel.task !== "vision";
  controls();
}

async function discoverModels() {
  const headers = shared && serverKey ? {Authorization: "Bearer " + serverKey} : {};
  const response = await fetch("/v1/models", {headers});
  if (!response.ok) throw new Error((await response.json()).error.message);
  available = (await response.json()).data;
  const model = available.find(item => item.id === currentModel?.id)
    || available.find(item => item.status === "ready") || available[0];
  if (shared) {
    $("model-select").replaceChildren(...available.map(item =>
      new Option(item.id + (item.status ? " · " + item.status : ""), item.id)));
    $("model-picker").hidden = !available.length;
    $("refresh-models").hidden = false;
    $("sign-out").hidden = false;
    if (model) $("model-select").value = model.id;
  }
  if (currentModel && currentModel.id !== model?.id) resetConversation();
  setModel(model);
  status(model ? (model.status === "loading" ? "Model loading. Refresh models to check readiness." : "Ready.")
    : (shared ? "No deployed models are available to this key." : "No model is running. Start one with infernik serve."));
}

function signOut() {
  serverKey = "";
  available = [];
  resetConversation();
  setModel(null);
  $("model-picker").hidden = true;
  $("refresh-models").hidden = true;
  $("sign-out").hidden = true;
  $("server-login").hidden = false;
  $("server-key").value = "";
}

$("server-login").onsubmit = async event => {
  event.preventDefault();
  const button = $("server-login").querySelector("button");
  serverKey = $("server-key").value.trim();
  button.disabled = true;
  try {
    await discoverModels();
    $("server-login").hidden = true;
    $("server-key").value = "";
    if (currentModel) $("prompt").focus();
  } catch (error) {
    signOut();
    status(error.message);
  } finally { button.disabled = false; }
};
$("sign-out").onclick = () => { signOut(); status("Signed out."); };
$("refresh-models").onclick = () => discoverModels().catch(error => { signOut(); status(error.message); });
$("model-select").onchange = () => {
  resetConversation();
  setModel(available.find(model => model.id === $("model-select").value));
};

const settingsForm = $("settings-form");
const settingsDialog = $("settings-dialog");
let savedSettings;
async function loadSettings(open = false) {
  if (open && !settingsDialog.open) settingsDialog.showModal();
  $("settings-save").disabled = true;
  $("settings-status").textContent = "Loading…";
  try {
    const response = await fetch("/api/settings");
    if (!response.ok) throw new Error("Settings are not available from this runner.");
    const {settings, models, active, invalid} = await response.json();
    savedSettings = settings;
    const model = settingsForm.elements.namedItem("model");
    model.replaceChildren(new Option("Choose at startup", ""));
    for (const alias of new Set([...models, ...(settings.model ? [settings.model] : [])])) {
      model.add(new Option(alias, alias));
    }
    for (const [key, value] of Object.entries(settings)) {
      const field = settingsForm.elements.namedItem(key);
      if (field.type === "checkbox") field.checked = value;
      else field.value = value;
    }
    if (active.model) $("tokens").value = active.max_tokens;
    $("settings-status").textContent = invalid ? invalid + " Correct the file and reopen Settings." : "";
    $("settings-save").disabled = !!invalid;
  } catch (error) { $("settings-status").textContent = error.message; }
}
$("settings-open").onclick = () => loadSettings(true);
$("settings-close").onclick = () => settingsDialog.close();
settingsForm.onsubmit = async event => {
  event.preventDefault();
  const changes = {};
  for (const [key, value] of Object.entries(savedSettings)) {
    const field = settingsForm.elements.namedItem(key);
    const next = field.type === "checkbox" ? field.checked : field.type === "number" ? field.valueAsNumber : field.value.trim();
    if (next !== value) changes[key] = next;
  }
  if (!Object.keys(changes).length) {
    $("settings-status").textContent = "No changes.";
    return;
  }
  $("settings-save").disabled = true;
  try {
    const response = await fetch("/api/settings", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(changes)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error.message);
    savedSettings = result.settings;
    $("settings-status").textContent = "Saved. Restart Infernik to apply runner settings.";
  } catch (error) { $("settings-status").textContent = error.message; }
  finally { $("settings-save").disabled = false; }
};
const modelsDialog = $("models-dialog");
const modelsStatus = $("models-status");
const addModel = $("model-add");
const moveModel = $("model-move");
const ggufForm = $("model-gguf");
const transformersForm = $("model-transformers");
const modelfileForm = $("model-modelfile");
const ggufNumbers = ["context", "gpu_layers", "threads", "draft_max"];
let modelJobActive = false;
let installedModels = [];
let reviewedModelfile = null;

async function modelRequest(path, body) {
  const response = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"},
                                           body: JSON.stringify(body)} : {});
  const result = await response.json();
  if (!response.ok) throw Error(result.error?.message || "Model operation failed.");
  return result;
}
async function refreshInstalled() {
  const {models, active} = await modelRequest("/api/models");
  installedModels = models;
  const list = $("installed-models");
  list.replaceChildren();
  for (const model of models) {
    const row = document.createElement("li");
    const title = document.createElement("strong");
    title.textContent = model.alias;
    const path = document.createElement("div");
    path.textContent = [model.backend, model.placement, model.path].join(" · ");
    row.append(title, path);
    if (model.projector || model.draft) {
      const sidecars = document.createElement("div");
      sidecars.textContent = [model.projector && "Projector: " + model.projector,
                              model.draft && "Draft: " + model.draft].filter(Boolean).join(" · ");
      row.append(sidecars);
    }
    const action = (label, handler) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = label;
      button.disabled = model.alias === active;
      button.onclick = handler;
      row.append(button);
    };
    if (model.placement !== "reference") action("Move", () => {
      moveModel.elements.namedItem("alias").value = model.alias;
      moveModel.hidden = false;
      moveModel.elements.namedItem("storage").focus();
    });
    if (model.backend === "gguf") action("GGUF settings", () => {
      ggufForm.elements.namedItem("alias").value = model.alias;
      for (const key of [...ggufNumbers, "flash_attention", "speculative"]) {
        const value = model.gguf_options[key];
        ggufForm.elements.namedItem(key).value = value === "none" ? "" : value ?? "";
      }
      ggufForm.hidden = false;
      ggufForm.elements.namedItem("context").focus();
    });
    if (model.backend === "transformers") action("Transformers settings", () => {
      transformersForm.elements.namedItem("alias").value = model.alias;
      transformersForm.elements.namedItem("use_hub_kernels").checked = model.use_hub_kernels;
      transformersForm.hidden = false;
      transformersForm.elements.namedItem("use_hub_kernels").focus();
    });
    action("Remove", () => {
      const effect = model.placement === "reference" ? "Keep source files." : "Delete the managed copy.";
      if (confirm(`Remove ${model.alias}? ${effect}\n${model.path}`)) {
        runModelJob({operation: "remove", alias: model.alias, confirmed: true});
      }
    });
    list.append(row);
  }
  if (!models.length) list.textContent = "No installed models.";
}
async function runModelJob(body) {
  if (modelJobActive) return;
  modelJobActive = true;
  modelsStatus.textContent = "Starting model operation…";
  try {
    const {id} = await modelRequest("/api/model-jobs", body);
    while (true) {
      const job = await modelRequest("/api/model-jobs/" + encodeURIComponent(id));
      if (job.status === "failed") throw Error(job.message);
      if (job.status === "complete") {
        if (job.preview) {
          modelsStatus.textContent = "Review the selected files, settings, and unsupported directives.";
          return job.preview;
        }
        modelsStatus.textContent = job.leftover ? "Completed. Clean up " + job.leftover : "Completed.";
        await refreshInstalled();
        moveModel.hidden = true;
        ggufForm.hidden = true;
        transformersForm.hidden = true;
        return job;
      }
      modelsStatus.textContent = job.message + "…";
      await new Promise(resolve => setTimeout(resolve, 750));
    }
  } catch (error) { modelsStatus.textContent = error.message; }
  finally { modelJobActive = false; }
}
$("models-open").onclick = () => {
  modelsDialog.showModal();
  refreshInstalled().catch(error => { modelsStatus.textContent = error.message; });
};
$("models-close").onclick = () => modelsDialog.close();
addModel.onchange = () => {
  const operation = addModel.elements.namedItem("operation").value;
  for (const [name, disabled] of Object.entries({projector: operation === "pull", draft: operation === "pull",
      revision: operation !== "pull", storage: operation === "register"})) {
    addModel.elements.namedItem(name).disabled = disabled;
  }
};
addModel.onchange();
function clearModelfileReview() {
  reviewedModelfile = null;
  $("modelfile-preview").hidden = $("modelfile-apply").hidden = true;
  modelfileForm.elements.namedItem("storage").disabled =
    modelfileForm.elements.namedItem("operation").value !== "import-modelfile";
}
modelfileForm.oninput = clearModelfileReview;
clearModelfileReview();
modelfileForm.onsubmit = async event => {
  event.preventDefault();
  clearModelfileReview();
  const body = Object.fromEntries([...new FormData(modelfileForm)].filter(([, value]) => value));
  const signature = JSON.stringify(body);
  const preview = await runModelJob({operation: "preview-modelfile", source: body.source, alias: body.alias});
  if (!preview || signature !== JSON.stringify(Object.fromEntries(
      [...new FormData(modelfileForm)].filter(([, value]) => value)))) return;
  reviewedModelfile = {...body, review: preview.review};
  $("modelfile-preview").textContent = [
    `Install as ${body.alias} (${preview.backend}, ${preview.task})`,
    ...preview.files,
    "Settings: " + JSON.stringify(preview.gguf_options),
    ...preview.warnings,
  ].join("\n");
  $("modelfile-preview").hidden = $("modelfile-apply").hidden = false;
};
$("modelfile-apply").onclick = async () => {
  if (!reviewedModelfile || !confirm("Apply the reviewed Modelfile? Unsupported directives will not be applied.")) return;
  if (await runModelJob({...reviewedModelfile, confirmed: true})) clearModelfileReview();
};
addModel.onsubmit = event => {
  event.preventDefault();
  const body = Object.fromEntries([...new FormData(addModel)].filter(([, value]) => value));
  if (body.draft) body.gguf_options = {speculative: "dspark"};
  runModelJob(body);
};
ggufForm.onsubmit = event => {
  event.preventDefault();
  const {alias, ...values} = Object.fromEntries(new FormData(ggufForm));
  const gguf_options = Object.fromEntries(Object.entries(values).map(([key, value]) =>
    [key, !value ? null : ggufNumbers.includes(key) ? Number(value) : value]));
  if (!gguf_options.speculative) gguf_options.draft_max = null;
  runModelJob({operation: "configure-gguf", alias, gguf_options});
};
transformersForm.onsubmit = event => {
  event.preventDefault();
  const alias = transformersForm.elements.namedItem("alias").value;
  const use_hub_kernels = transformersForm.elements.namedItem("use_hub_kernels").checked;
  runModelJob({operation: "configure-transformers", alias, use_hub_kernels});
};
moveModel.onsubmit = event => {
  event.preventDefault();
  const {alias, storage} = Object.fromEntries(new FormData(moveModel));
  const item = installedModels.find(model => model.alias === alias);
  if (item && confirm(`Move ${alias} from\n${item.path}\nto the storage root\n${storage}?`)) {
    runModelJob({operation: "move", alias, storage});
  }
};
fetch("/api/mode").then(response => response.json()).then(async mode => {
  shared = mode.shared;
  if (shared) {
    $("settings-open").hidden = true;
    $("hint").textContent = mode.log_conversations
      ? "This server records prompts, image attachments, and replies."
      : "Connect to a model with an access key issued by your server administrator.";
    signOut();
    status("Enter your access key to connect.");
  } else {
    $("models-open").hidden = false;
    await discoverModels();
    if (currentModel?.task === "vision") {
      $("hint").textContent = "Ask a question or attach an image. Your conversation stays on this machine.";
    }
    loadSettings(location.hash === "#settings");
  }
}).catch(() => status("Could not connect to Infernik. Check the terminal and reload."));
