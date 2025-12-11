// Утилиты для работы с приложением

// Функция для безопасного сохранения в localStorage
function safeSetItem(key, value) {
  try {
    localStorage.setItem(key, typeof value === 'string' ? value : JSON.stringify(value));
    return true;
  } catch (e) {
    console.warn('Failed to save to localStorage:', e);
    return false;
  }
}

// Функция для безопасного чтения из localStorage
function safeGetItem(key, defaultValue = null) {
  try {
    const item = localStorage.getItem(key);
    if (item === null) return defaultValue;
    try {
      return JSON.parse(item);
    } catch {
      return item;
    }
  } catch (e) {
    console.warn('Failed to read from localStorage:', e);
    return defaultValue;
  }
}

// Функция для удаления из localStorage
function safeRemoveItem(key) {
  try {
    localStorage.removeItem(key);
    return true;
  } catch (e) {
    console.warn('Failed to remove from localStorage:', e);
    return false;
  }
}

// Функция для дебаунса
function debounce(func, wait) {
  let timeout;
  return function executedFunction(...args) {
    const later = () => {
      clearTimeout(timeout);
      func(...args);
    };
    clearTimeout(timeout);
    timeout = setTimeout(later, wait);
  };
}

// Функция для форматирования времени
function formatTime(date) {
  if (!date) date = new Date();
  if (typeof date === 'string') date = new Date(date);
  
  const hours = date.getHours().toString().padStart(2, '0');
  const minutes = date.getMinutes().toString().padStart(2, '0');
  return `${hours}:${minutes}`;
}

// Функция для форматирования даты
function formatDate(date) {
  if (!date) date = new Date();
  if (typeof date === 'string') date = new Date(date);
  
  const today = new Date();
  const diffTime = Math.abs(today - date);
  const diffDays = Math.ceil(diffTime / (1000 * 60 * 60 * 24));
  
  if (diffDays === 0) return 'Сегодня';
  if (diffDays === 1) return 'Вчера';
  if (diffDays < 7) return `${diffDays} дней назад`;
  
  return date.toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', year: 'numeric' });
}

// Функция для обрезки текста
function truncateText(text, maxLength = 100) {
  if (!text || text.length <= maxLength) return text;
  return text.slice(0, maxLength) + '...';
}

// Функция для проверки онлайн статуса
function isOnline() {
  return navigator.onLine;
}

// Функция для копирования в буфер обмена
async function copyToClipboard(text) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    } else {
      // Fallback для старых браузеров
      const textArea = document.createElement('textarea');
      textArea.value = text;
      textArea.style.position = 'fixed';
      textArea.style.opacity = '0';
      document.body.appendChild(textArea);
      textArea.select();
      const success = document.execCommand('copy');
      document.body.removeChild(textArea);
      return success;
    }
  } catch (e) {
    console.error('Failed to copy to clipboard:', e);
    return false;
  }
}

// Экспорт для использования в других файлах
if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    safeSetItem,
    safeGetItem,
    safeRemoveItem,
    debounce,
    formatTime,
    formatDate,
    truncateText,
    isOnline,
    copyToClipboard
  };
} else if (typeof window !== 'undefined') {
  window.Utils = {
    safeSetItem,
    safeGetItem,
    safeRemoveItem,
    debounce,
    formatTime,
    formatDate,
    truncateText,
    isOnline,
    copyToClipboard
  };
}

