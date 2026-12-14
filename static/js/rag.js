document.addEventListener("DOMContentLoaded", () => {
    const uploadForm = document.getElementById("ragUploadForm");
    const fileInput = document.getElementById("rag-file");
    const uploadBtn = document.getElementById("ragUploadBtn");
    const uploadStatus = document.getElementById("uploadStatus");

    const queryInput = document.getElementById("rag-query");
    const countInput = document.getElementById("rag-count");
    const generateBtn = document.getElementById("ragGenerateBtn");
    
    const resultsContainer = document.getElementById("ragResults");
    const sourcesContainer = document.getElementById("rag-sources");
    const questionList = document.getElementById("rag-question-list");

    // Index Upload
    uploadForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const file = fileInput.files[0];
        if (!file) return;

        uploadBtn.disabled = true;
        uploadBtn.innerText = "Indexing File...";
        uploadStatus.classList.add("hidden");

        const formData = new FormData();
        formData.append("file", file);

        try {
            const resp = await fetch("/api/rag/upload", {
                method: "POST",
                body: formData
            });
            const data = await resp.json();

            if (resp.ok) {
                uploadStatus.innerText = `Indexing complete! Loaded ${data.chunks_indexed} chunks from ${data.filename}.`;
                uploadStatus.classList.remove("hidden");
                uploadStatus.className = "mt-4 p-3 rounded-lg bg-emerald-950/30 border border-emerald-500/30 text-emerald-300 text-sm";
            } else {
                showUploadError(data.error || "Failed to index file.");
            }
        } catch (err) {
            showUploadError(err.message || "An error occurred.");
        } finally {
            uploadBtn.disabled = false;
            uploadBtn.innerText = "Upload & Index";
        }
    });

    function showUploadError(msg) {
        uploadStatus.innerText = `Error: ${msg}`;
        uploadStatus.classList.remove("hidden");
        uploadStatus.className = "mt-4 p-3 rounded-lg bg-rose-950/30 border border-rose-500/30 text-rose-300 text-sm";
    }

    // Grounded Generation
    generateBtn.addEventListener("click", async () => {
        const query = queryInput.value.trim();
        const count = parseInt(countInput.value) || 3;

        if (!query) {
            alert("Please provide a search topic/query.");
            return;
        }

        generateBtn.disabled = true;
        generateBtn.innerText = "Querying Index & Generating...";
        resultsContainer.classList.add("hidden");
        questionList.innerHTML = "";
        sourcesContainer.innerHTML = "";

        try {
            const resp = await fetch("/api/rag/generate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query, count })
            });
            const data = await resp.json();

            if (resp.ok) {
                // Populate Sources
                if (data.retrieved_sources && data.retrieved_sources.length > 0) {
                    data.retrieved_sources.forEach(src => {
                        const span = document.createElement("span");
                        span.className = "px-3 py-1 rounded bg-gray-800 border border-white/10 text-xs text-white/80";
                        span.innerText = src;
                        sourcesContainer.appendChild(span);
                    });
                } else {
                    sourcesContainer.innerHTML = `<span class="text-xs text-white/50">None (using general knowledge fallback)</span>`;
                }

                // Populate Questions
                if (data.questions && data.questions.length > 0) {
                    data.questions.forEach(q => {
                        const li = document.createElement("li");
                        li.className = "p-4 rounded-xl bg-gray-800/40 border border-white/10 flex flex-col gap-2";
                        li.innerHTML = `
                            <div class="text-base text-white/90 font-medium">${q.text}</div>
                            <div class="flex items-center gap-3 text-xs text-white/55">
                                <span class="px-2 py-0.5 rounded bg-indigo-950/50 border border-indigo-500/30 text-indigo-300">${q.difficulty}</span>
                                <span class="px-2 py-0.5 rounded bg-purple-950/50 border border-purple-500/30 text-purple-300">Bloom: ${q.bloom}</span>
                            </div>
                        `;
                        questionList.appendChild(li);
                    });
                } else {
                    questionList.innerHTML = `<div class="text-white/50 text-sm">No questions generated.</div>`;
                }

                resultsContainer.classList.remove("hidden");
            } else {
                alert(`Generation failed: ${data.error}`);
            }
        } catch (err) {
            alert(`An error occurred: ${err.message}`);
        } finally {
            generateBtn.disabled = false;
            generateBtn.innerText = "Generate Grounded Questions";
        }
    });
});
