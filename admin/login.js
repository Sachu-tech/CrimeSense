// ==========================================
// CRIMESENSE ADMIN LOGIN
// ==========================================

const API_URL = "http://127.0.0.1:8000";


// ==========================================
// GET HTML ELEMENTS
// ==========================================

const loginForm = document.getElementById("loginForm");

const usernameInput = document.getElementById("username");

const passwordInput = document.getElementById("password");

const errorMessage = document.getElementById("errorMessage");


// ==========================================
// CHECK IF ALREADY LOGGED IN
// ==========================================

const existingToken = localStorage.getItem("adminToken");

if (existingToken) {

    window.location.href = "index.html";

}


// ==========================================
// LOGIN FUNCTION
// ==========================================

loginForm.addEventListener("submit", async function (event) {

    event.preventDefault();


    const username = usernameInput.value.trim();

    const password = passwordInput.value;


    // Clear previous error

    errorMessage.textContent = "";


    try {

        const response = await fetch(
            `${API_URL}/admin/login`,
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify({
                    username: username,
                    password: password
                })
            }
        );


        const result = await response.json();


        // Login failed

        if (!response.ok) {

            errorMessage.textContent =
                result.detail || "Incorrect username or password!";

            passwordInput.value = "";

            passwordInput.focus();

            return;

        }


        // Save secure token

        localStorage.setItem(
            "adminToken",
            result.token
        );


        // Open Admin Dashboard

        window.location.href = "index.html";


    } catch (error) {

        console.error("Login error:", error);

        errorMessage.textContent =
            "Cannot connect to CrimeSense backend.";

    }

});