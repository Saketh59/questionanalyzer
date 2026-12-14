document.addEventListener("DOMContentLoaded", () => {
    const inputArea = document.getElementById("agentInput");
    const sendBtn = document.getElementById("agentSendBtn");
    const chatHistory = document.getElementById("chatHistory");
    const exampleList = document.getElementById("example-queries");

    // Preference Elements
    const prefDifficulty = document.getElementById("pref-difficulty");
    const prefBloom = document.getElementById("pref-bloom");
    const prefMarks = document.getElementById("pref-marks");
    const savePrefBtn = document.getElementById("savePreferencesBtn");

    // Pipeline steps
    const steps = ["ocr", "analysis", "rag", "generation", "validation", "export"];

    function resetPipeline() {
        steps.forEach(s => {
            const el = document.getElementById(`step-${s}`);
            if (el) {
                el.classList.add("opacity-40");
                el.classList.remove("border-indigo-500/50", "bg-indigo-950/20", "opacity-100");
                const numEl = el.querySelector(".step-num");
                if (numEl) {
                    numEl.classList.remove("bg-indigo-600", "border-indigo-400");
                    numEl.classList.add("bg-gray-900", "border-white/10");
                }
            }
        });
    }

    function setPipelineStep(stepId) {
        const el = document.getElementById(`step-${stepId}`);
        if (el) {
            el.classList.remove("opacity-40");
            el.classList.add("border-indigo-500/50", "bg-indigo-950/20", "opacity-100");
            const numEl = el.querySelector(".step-num");
            if (numEl) {
                numEl.classList.remove("bg-gray-900", "border-white/10");
                numEl.classList.add("bg-indigo-600", "border-indigo-400");
            }
        }
    }

    async function simulatePipelineActivity(mode = "generate") {
        resetPipeline();
        // Step 1: OCR & Extraction
        setPipelineStep("ocr");
        await delay(800);
        // Step 2: Parallel Analysis
        setPipelineStep("analysis");
        await delay(1200);
        
        if (mode === "generate") {
            // Step 3: RAG Grounding
            setPipelineStep("rag");
            await delay(900);
            // Step 4: Generation
            setPipelineStep("generation");
            await delay(1400);
            // Step 5: Validation Loop
            setPipelineStep("validation");
        } else {
            // Step 6: Export
            setPipelineStep("export");
        }
    }

    const delay = ms => new Promise(res => setTimeout(res, ms));

    // Load Chat History
    async function loadChatHistory() {
        try {
            const resp = await fetch("/api/agent/history");
            if (resp.ok) {
                const data = await resp.json();
                const messages = data.history || [];
                if (messages.length > 0) {
                    chatHistory.innerHTML = "";
                    messages.forEach(msg => {
                        if (msg.role === "user") {
                            addUserBubble(msg.content);
                        } else {
                            addAIBubble(msg.content);
                        }
                    });
                }
            }
        } catch (e) {
            console.error("Failed to load chat history:", e);
        }
    }

    // Load Preferences
    async function loadPreferences() {
        try {
            const resp = await fetch("/api/preferences/load");
            if (resp.ok) {
                const data = await resp.json();
                if (prefDifficulty) prefDifficulty.value = data.difficulty || "any";
                if (prefBloom) prefBloom.value = data.bloom || "any";
                if (prefMarks) prefMarks.value = data.marks_distribution || "";
                
                const formats = data.question_types || [];
                document.querySelectorAll(".pref-format").forEach(cb => {
                    cb.checked = formats.includes(cb.value);
                });
            }
        } catch (e) {
            console.error("Failed to load preferences:", e);
        }
    }

    loadPreferences();
    loadChatHistory();

    // Save Preferences
    if (savePrefBtn) {
        savePrefBtn.addEventListener("click", async () => {
            savePrefBtn.disabled = true;
            savePrefBtn.innerText = "Saving Profile...";

            const selectedFormats = [];
            document.querySelectorAll(".pref-format:checked").forEach(cb => {
                selectedFormats.push(cb.value);
            });

            const payload = {
                difficulty: prefDifficulty.value,
                bloom: prefBloom.value,
                marks_distribution: prefMarks.value.trim(),
                question_types: selectedFormats
            };

            try {
                const resp = await fetch("/api/preferences/save", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });
                const data = await resp.json();
                if (resp.ok) {
                    alert(data.message || "Preferences saved successfully!");
                } else {
                    alert("Error: " + data.error);
                }
            } catch (err) {
                alert("Failed to save profile: " + err.message);
            } finally {
                savePrefBtn.disabled = false;
                savePrefBtn.innerText = "Save Preferences";
            }
        });
    }

    // Click example queries
    if (exampleList) {
        exampleList.querySelectorAll("li").forEach(li => {
            li.addEventListener("click", () => {
                let query = li.innerText;
                if (query.startsWith('"') && query.endsWith('"')) {
                    query = query.slice(1, -1);
                }
                inputArea.value = query;
                inputArea.focus();
            });
        });
    }

    // Send Message
    async function sendMessage() {
        let query = inputArea.value.trim();
        
        const chatDocUpload = document.getElementById("chatDocUpload");
        const chatUploadPreview = document.getElementById("chatUploadPreview");
        const files = chatDocUpload ? chatDocUpload.files : null;

        if (!query && (!files || files.length === 0)) return;

        // If only files were attached, provide a default request
        if (!query && files && files.length > 0) {
            query = "I have uploaded some reference document(s). Please analyze them and suggest or generate questions based on their content.";
        }

        inputArea.value = "";
        addUserBubble(query);

        // Upload and index attached files if present
        if (files && files.length > 0) {
            const indexLoadingId = addLoadingBubble(`Uploading and indexing ${files.length} document(s)...`);
            for (let i = 0; i < files.length; i++) {
                const file = files[i];
                const loadingEl = document.getElementById(indexLoadingId);
                if (loadingEl) {
                    const contentEl = loadingEl.querySelector(".bubble-content");
                    if (contentEl) {
                        contentEl.innerText = `Indexing document ${i + 1} of ${files.length}: "${file.name}"...`;
                    }
                }

                const formData = new FormData();
                formData.append("file", file);

                try {
                    await fetch("/api/rag/upload", {
                        method: "POST",
                        body: formData
                    });
                } catch (err) {
                    console.error("RAG indexing failed for file:", file.name, err);
                }
            }
            removeLoadingBubble(indexLoadingId);
            chatDocUpload.value = "";
            if (chatUploadPreview) chatUploadPreview.innerHTML = "";
        }

        const loadingId = addLoadingBubble("Thinking and executing tools...");
        
        // Determine mode based on text keywords for visualizer pipeline
        const mode = query.toLowerCase().includes("generate") ? "generate" : "analyze";
        simulatePipelineActivity(mode);

        try {
            const resp = await fetch("/api/agent/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query })
            });
            const data = await resp.json();

            removeLoadingBubble(loadingId);

            if (resp.ok) {
                addAIBubble(data.response);
                if (mode === "generate") {
                    setPipelineStep("validation");
                } else {
                    setPipelineStep("export");
                }
            } else {
                addAIBubble(`Error: ${data.error || "Failed to execute agent request."}`);
                resetPipeline();
            }
        } catch (err) {
            removeLoadingBubble(loadingId);
            addAIBubble(`Error: ${err.message || "A network error occurred."}`);
            resetPipeline();
        }
    }

    sendBtn.addEventListener("click", sendMessage);
    inputArea.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            sendMessage();
        }
    });

    function addUserBubble(text) {
        const div = document.createElement("div");
        div.className = "flex items-start gap-3 justify-end";
        div.innerHTML = `
            <div class="p-3 rounded-2xl rounded-tr-none bg-indigo-600 border border-indigo-500 text-white max-w-xl text-sm whitespace-pre-wrap leading-relaxed">
                ${escapeHtml(text)}
            </div>
            <div class="w-8 h-8 rounded-full bg-indigo-700 flex items-center justify-center text-sm font-semibold shadow">U</div>
        `;
        chatHistory.appendChild(div);
        scrollToBottom();
    }

    function addAIBubble(text) {
        const div = document.createElement("div");
        div.className = "flex items-start gap-3";
        
        const draftMatch = text.match(/\[DRAFT_STATE:(draft_\w+)\]/);
        let cleanText = text;
        let draftId = null;
        if (draftMatch) {
            draftId = draftMatch[1];
            cleanText = text.replace(/\[DRAFT_STATE:(draft_\w+)\]/, "").trim();
        }

        // Render Markdown using marked.js if available
        let renderedHtml = cleanText;
        if (window.marked && window.marked.parse) {
            renderedHtml = window.marked.parse(cleanText);
        } else {
            renderedHtml = escapeHtml(cleanText).replace(/\n/g, "<br>");
        }

        div.innerHTML = `
            <div class="w-8 h-8 rounded-full bg-indigo-600 flex items-center justify-center text-sm font-semibold shadow shadow-indigo-500/30">AI</div>
            <div class="flex-1 flex flex-col gap-2">
                <div class="markdown-body p-3 rounded-2xl rounded-tl-none bg-gray-800 border border-white/10 text-white/90 max-w-xl text-sm leading-relaxed">
                    ${renderedHtml}
                </div>
                ${draftId ? `
                <div class="flex gap-2 mt-1">
                    <button class="approve-btn px-4 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 transition text-xs font-semibold text-white">Approve & Export</button>
                    <button class="reject-btn px-4 py-1.5 rounded bg-rose-600 hover:bg-rose-500 transition text-xs font-semibold text-white">Reject & Regenerate</button>
                </div>
                ` : ""}
            </div>
        `;
        chatHistory.appendChild(div);
        scrollToBottom();

        if (draftId) {
            const approveBtn = div.querySelector(".approve-btn");
            const rejectBtn = div.querySelector(".reject-btn");

            approveBtn.addEventListener("click", async () => {
                approveBtn.disabled = true;
                rejectBtn.disabled = true;
                approveBtn.innerText = "Saving & Exporting...";
                setPipelineStep("export");
                try {
                    const resp = await fetch("/api/agent/approve", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ draft_id: draftId })
                    });
                    const data = await resp.json();
                    if (resp.ok) {
                        addAIBubble(`### Approved successfully!\n${data.message}\n\n${data.summary}\n\n👉 **[Print / Save as PDF](/api/export/pdf?draft_id=${draftId})**`);
                        approveBtn.parentElement.remove();
                    } else {
                        addAIBubble(`Error: ${data.error || "Failed to approve draft."}`);
                        approveBtn.disabled = false;
                        rejectBtn.disabled = false;
                        approveBtn.innerText = "Approve & Export";
                    }
                } catch (err) {
                    addAIBubble(`Error: ${err.message}`);
                    approveBtn.disabled = false;
                    rejectBtn.disabled = false;
                    approveBtn.innerText = "Approve & Export";
                }
            });

            rejectBtn.addEventListener("click", async () => {
                const feedback = prompt("Please provide feedback for regeneration (e.g., 'Make questions harder', 'Focus on CO4'):");
                if (feedback === null) return;
                
                approveBtn.disabled = true;
                rejectBtn.disabled = true;
                rejectBtn.innerText = "Regenerating...";
                
                simulatePipelineActivity("generate");

                try {
                    const resp = await fetch("/api/agent/reject", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ draft_id: draftId, feedback: feedback || "Regenerate questions." })
                    });
                    const data = await resp.json();
                    if (resp.ok) {
                        addAIBubble(data.response);
                        rejectBtn.parentElement.remove();
                    } else {
                        addAIBubble(`Error: ${data.error || "Failed to regenerate draft."}`);
                        approveBtn.disabled = false;
                        rejectBtn.disabled = false;
                        rejectBtn.innerText = "Reject & Regenerate";
                    }
                } catch (err) {
                    addAIBubble(`Error: ${err.message}`);
                    approveBtn.disabled = false;
                    rejectBtn.disabled = false;
                    rejectBtn.innerText = "Reject & Regenerate";
                }
            });
        }
    }

    function addLoadingBubble(customText) {
        const id = "loading-" + Date.now();
        const div = document.createElement("div");
        div.id = id;
        div.className = "flex items-start gap-3 animate-pulse";
        div.innerHTML = `
            <div class="w-8 h-8 rounded-full bg-indigo-600 flex items-center justify-center text-sm font-semibold shadow shadow-indigo-500/30">AI</div>
            <div class="bubble-content p-3 rounded-2xl rounded-tl-none bg-gray-800 border border-white/10 text-white/50 max-w-xl text-sm">
                ${customText || "Thinking and executing tools..."}
            </div>
        `;
        chatHistory.appendChild(div);
        scrollToBottom();
        return id;
    }

    function removeLoadingBubble(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function scrollToBottom() {
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    function escapeHtml(text) {
        return text
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    // Staged File Upload Listeners
    const chatDocUpload = document.getElementById("chatDocUpload");
    const chatAttachBtn = document.getElementById("chatAttachBtn");
    const chatUploadPreview = document.getElementById("chatUploadPreview");

    if (chatAttachBtn && chatDocUpload) {
        chatAttachBtn.addEventListener("click", () => {
            chatDocUpload.click();
        });

        chatDocUpload.addEventListener("change", () => {
            if (!chatUploadPreview) return;
            chatUploadPreview.innerHTML = "";
            const files = chatDocUpload.files;
            if (files.length > 0) {
                // Show a list of files with a clip icon and clear button
                const header = document.createElement("div");
                header.className = "flex items-center gap-1.5 font-semibold text-indigo-400 mb-1 w-full";
                header.innerHTML = `
                    <svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
                      <path stroke-linecap="round" stroke-linejoin="round" d="M18.375 12.739l-7.693 7.693a4.5 4.5 0 01-6.364-6.364l10.94-10.94A3 3 0 1119.5 7.372L8.552 18.32a1.5 1.5 0 01-2.122-2.122L16.45 6.253" />
                    </svg>
                    <span>Staged Files (${files.length}):</span>
                    <button type="button" id="clearStagedDocs" class="ml-auto text-[10px] text-rose-400 hover:text-rose-300 hover:underline">Clear all</button>
                `;
                chatUploadPreview.appendChild(header);

                const list = document.createElement("div");
                list.className = "flex flex-wrap gap-1.5 w-full";
                for (let i = 0; i < files.length; i++) {
                    const item = document.createElement("span");
                    item.className = "px-2.5 py-1 rounded bg-indigo-950/60 border border-indigo-500/30 text-[11px] text-indigo-200 flex items-center gap-1";
                    item.innerText = files[i].name;
                    list.appendChild(item);
                }
                chatUploadPreview.appendChild(list);

                const clearBtn = chatUploadPreview.querySelector("#clearStagedDocs");
                if (clearBtn) {
                    clearBtn.addEventListener("click", () => {
                        chatDocUpload.value = "";
                        chatUploadPreview.innerHTML = "";
                    });
                }
            }
        });
    }
});
