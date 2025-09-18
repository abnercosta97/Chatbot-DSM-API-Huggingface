class ChatbotUI {
  constructor() {
    this.messagesContainer = document.getElementById("messages");
    this.messageInput = document.getElementById("message-input");
    this.sendButton = document.getElementById("send-button");
    this.initializeEventListeners();
    this.setupSuggestions();
    this.scrollToBottom();
  }

  initializeEventListeners() {
    this.sendButton.addEventListener("click", () => this.sendMessage());
    this.messageInput.addEventListener("keypress", (e) => {
      if (e.key === "Enter") {
        this.sendMessage();
      }
    });

    this.messageInput.addEventListener("input", () => {
      this.sendButton.disabled = !this.messageInput.value.trim();
    });
  }

  setupSuggestions() {
    const chips = document.querySelectorAll(".suggestion-chip");
    chips.forEach((chip) => {
      chip.addEventListener("click", () => {
        const message = chip.getAttribute("data-message");
        this.messageInput.value = message;
        this.sendMessage();
      });
    });
  }

  async sendMessage() {
    const message = this.messageInput.value.trim();
    if (!message) return;

    // Add user message
    this.addMessage(message, "user");
    this.messageInput.value = "";
    this.sendButton.disabled = true;

    // Show typing indicator
    this.showTypingIndicator();

    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ message }),
      });

      const data = await response.json();

      // Remove typing indicator
      this.removeTypingIndicator();

      if (data.status === "success") {
        this.addMessage(data.response, "bot");
      } else {
        this.addMessage("Desculpe, ocorreu um erro. Tente novamente.", "bot");
      }
    } catch (error) {
      console.error("Error:", error);
      this.removeTypingIndicator();
      this.addMessage("Erro de conexão. Tente novamente.", "bot");
    }
  }

  addMessage(text, type) {
    const messageDiv = document.createElement("div");
    messageDiv.className = `message ${type}-message`;

    const now = new Date();
    const timeString = now.toLocaleTimeString("pt-BR", {
      hour: "2-digit",
      minute: "2-digit",
    });

    messageDiv.innerHTML = `
            <div class="message-content">
                <div class="message-avatar">
                    <i class="fas ${
                      type === "user" ? "fa-user" : "fa-robot"
                    }"></i>
                </div>
                <div class="message-bubble">
                    <p>${this.escapeHtml(text)}</p>
                </div>
            </div>
            <div class="message-time">${timeString}</div>
        `;

    this.messagesContainer.appendChild(messageDiv);
    this.scrollToBottom();
  }

  showTypingIndicator() {
    const typingDiv = document.createElement("div");
    typingDiv.className = "message bot-message";
    typingDiv.id = "typing-indicator";

    typingDiv.innerHTML = `
            <div class="message-content">
                <div class="message-avatar">
                    <i class="fas fa-robot"></i>
                </div>
                <div class="message-bubble">
                    <div class="typing-indicator">
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                    </div>
                </div>
            </div>
        `;

    this.messagesContainer.appendChild(typingDiv);
    this.scrollToBottom();
  }

  removeTypingIndicator() {
    const typingIndicator = document.getElementById("typing-indicator");
    if (typingIndicator) {
      typingIndicator.remove();
    }
  }

  scrollToBottom() {
    this.messagesContainer.scrollTop = this.messagesContainer.scrollHeight;
  }

  escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }
}

// Initialize chatbot when page loads
document.addEventListener("DOMContentLoaded", () => {
  new ChatbotUI();

  // Focus input field
  setTimeout(() => {
    document.getElementById("message-input").focus();
  }, 100);
});
