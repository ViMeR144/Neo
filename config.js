// Единая конфигурация для всего приложения
const CONFIG = {
  // API endpoints
  API: {
    // Определяем базовый URL API в зависимости от окружения
    BASE_URL: (() => {
      const hostname = window.location.hostname;
      if (hostname === 'localhost' || hostname === '127.0.0.1') {
        return 'http://localhost:8090/api/v1';
      }
      // Production URL - можно изменить на нужный
      return 'https://neochattest2.onrender.com/api/v1';
    })(),
    
    // Node.js сервер для чата и аутентификации
    NODE_SERVER: (() => {
      const hostname = window.location.hostname;
      if (hostname === 'localhost' || hostname === '127.0.0.1') {
        return 'http://localhost:3001';
      }
      return 'https://neochattest.onrender.com';
    })(),
    
    // Таймауты
    TIMEOUT: 30000, // 30 секунд
    RETRY_ATTEMPTS: 3,
    RETRY_DELAY: 1000, // 1 секунда
  },
  
  // Настройки чата
  CHAT: {
    MAX_MESSAGES: 100, // Максимум сообщений в истории
    MAX_TOKENS: 200,
    TEMPERATURE: 0.7,
    TOP_K: 50,
    TOP_P: 0.9,
    REPETITION_PENALTY: 1.1,
    TYPING_DELAY: 30, // Задержка между символами при печати (мс)
  },
  
  // Настройки UI
  UI: {
    ANIMATION_DURATION: 200,
    TOAST_DURATION: 2500,
    DEBOUNCE_DELAY: 300,
  },
  
  // Настройки аутентификации
  AUTH: {
    SESSION_KEY: 'authed',
    PROVIDER_KEY: 'provider',
    TOKEN_KEY: 'sessionToken',
    SESSION_TTL: 72 * 60 * 60 * 1000, // 72 часа в миллисекундах
  },
  
  // Настройки хранения
  STORAGE: {
    CHAT_HISTORY_KEY: 'neochat_history',
    SETTINGS_KEY: 'neochat_settings',
    CHAT_WIDTH_KEY: 'chatW',
    SIDEBAR_COLLAPSED_KEY: 'sidebarCollapsed',
    THEME_KEY: 'theme',
  },
};

// Экспорт для использования в других файлах
if (typeof module !== 'undefined' && module.exports) {
  module.exports = CONFIG;
} else if (typeof window !== 'undefined') {
  window.CONFIG = CONFIG;
}

