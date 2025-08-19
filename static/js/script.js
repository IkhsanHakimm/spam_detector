document.getElementById('detectButton').addEventListener('click', function() {
    const emailText = document.getElementById('emailText').value;

    fetch('/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
        },
        body: `email_text=${encodeURIComponent(emailText)}`,
    })
    .then(response => response.json())
    .then(data => {
        const resultDiv = document.getElementById('result');
        resultDiv.innerHTML = `Prediction: ${data.prediction}`;
    });
});
