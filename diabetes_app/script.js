const form = document.getElementById("predictForm");
form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const formData = new FormData(form);
  const payload = {};
  formData.forEach((value, key) => { payload[key] = parseFloat(value); });

  const response = await fetch("http://127.0.0.1:8000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  const result = await response.json();
  document.getElementById("result").innerText =
    result.prediction === 1 ? "⚠️ Likely Diabetes" : "✅ No Diabetes";
});
