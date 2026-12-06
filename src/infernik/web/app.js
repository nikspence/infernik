"use strict";

const $ = id => document.getElementById(id);
const history = [];
let currentModel, pending = [], controller, attaching = false;
const accepted = ["image/png", "image/jpeg", "image/webp"];

function status(text) { $("status").textContent = text; }
function controls() {
  $("send").disabled = !currentModel || !!controller || attaching;
  $("reset").disabled = !!controller || attaching;
  $("attach").disabled = !!controller || attaching;
  $("stop").hidden = !controller;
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
$("reset").onclick = () => {
  history.length = 0;
  pending = [];
  $("prompt").value = "";
  displayAttachments();
  document.querySelectorAll(".message").forEach(item => item.remove());
  $("welcome").hidden = false;
  status("New chat.");
  $("prompt").focus();
};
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
    const response = await fetch("/v1/chat/completions", {
      method: "POST", headers: {"Content-Type": "application/json"}, signal: controller.signal,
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
fetch("/v1/models").then(response => response.json()).then(result => {
  currentModel = result.data[0];
  if (!currentModel) {
    $("model").textContent = "Settings only";
    $("reset").hidden = true;
    $("composer").hidden = true;
    status("No model is running. Start one with infernik serve.");
    return;
  }
  $("model").textContent = currentModel.id + (currentModel.task === "vision" ? " · Vision" : " · Text");
  $("attach").hidden = currentModel.task !== "vision";
  if (currentModel.task === "vision") $("hint").textContent = "Ask a question or attach an image. Your conversation stays on this machine.";
  status("Ready.");
  controls();
}).catch(() => status("Could not connect to Infernik. Check the terminal and reload."));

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
loadSettings(location.hash === "#settings");
