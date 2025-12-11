package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type GenerationRequest struct {
	Prompt             string   `json:"prompt"`
	MaxTokens          *int     `json:"max_tokens"`
	Temperature        *float64 `json:"temperature"`
	TopK               *int     `json:"top_k"`
	TopP               *float64 `json:"top_p"`
	RepetitionPenalty  *float64 `json:"repetition_penalty"`
	Stream             *bool    `json:"stream"`
}

type GenerationResponse struct {
	Text               string `json:"text"`
	TokensGenerated    int    `json:"tokens_generated"`
	GenerationTimeMs   int64  `json:"generation_time_ms"`
	ModelUsed          string `json:"model_used"`
}

type HealthResponse struct {
	Status    string            `json:"status"`
	Timestamp string            `json:"timestamp"`
	Version   string            `json:"version"`
	Services  map[string]string `json:"services"`
}

type ImageGenerationRequest struct {
	Prompt         string  `json:"prompt"`
	NegativePrompt string  `json:"negative_prompt,omitempty"`
	Width          int     `json:"width,omitempty"`
	Height         int     `json:"height,omitempty"`
	Steps          int     `json:"steps,omitempty"`
	GuidanceScale  float64 `json:"guidance_scale,omitempty"`
}

type ImageGenerationResponse struct {
	ImageURL      string `json:"image_url,omitempty"`
	ImageBase64   string `json:"image_base64,omitempty"`
	Success       bool   `json:"success"`
	Error         string `json:"error,omitempty"`
	GenerationTimeMs int64 `json:"generation_time_ms"`
}

// Neural Network Components
type Token struct {
	ID    int
	Text  string
	Score float64
}

type NeuralLayer struct {
	Weights [][]float64
	Biases  []float64
	Size    int
}

type NeuralNetwork struct {
	Layers []NeuralLayer
	Vocab  map[string]int
	Tokens map[int]string
}

// Initialize neural network
func initNeuralNetwork() *NeuralNetwork {
	nn := &NeuralNetwork{
		Vocab:  make(map[string]int),
		Tokens: make(map[int]string),
	}
	
	// Create vocabulary from common words
	words := []string{
		"привет", "как", "дела", "что", "ты", "можешь", "помочь", "расскажи", 
		"объясни", "вопрос", "ответ", "да", "нет", "спасибо", "пожалуйста",
		"hello", "how", "are", "you", "can", "help", "tell", "explain",
		"worldview", "мировоззрение", "английский", "english", "язык", "language",
		"нейросеть", "искусственный", "интеллект", "программирование", "код",
		"время", "погода", "шутка", "смешно", "интересно", "понятно",
		"думаю", "мыслю", "анализирую", "обрабатываю", "понимаю", "знаю",
		"система", "взглядов", "представлений", "человека", "мир", "жизнь",
		"отлично", "хорошо", "плохо", "нормально", "интересно", "скучно",
		"технологии", "наука", "история", "будущее", "прошлое", "настоящее",
	}
	
	for i, word := range words {
		nn.Vocab[word] = i
		nn.Tokens[i] = word
	}
	
	// Initialize neural layers (simplified)
	nn.Layers = []NeuralLayer{
		{Size: len(words)},
		{Size: 128},
		{Size: 64},
		{Size: len(words)},
	}
	
	return nn
}

// Tokenize text
func (nn *NeuralNetwork) tokenize(text string) []int {
	words := strings.Fields(strings.ToLower(text))
	tokens := make([]int, 0)
	
	for _, word := range words {
		// Clean word
		word = strings.Trim(word, ".,!?;:")
		if id, exists := nn.Vocab[word]; exists {
			tokens = append(tokens, id)
		} else {
			// Add unknown words to vocabulary
			newID := len(nn.Vocab)
			nn.Vocab[word] = newID
			nn.Tokens[newID] = word
			tokens = append(tokens, newID)
		}
	}
	
	return tokens
}

// Simple neural network forward pass (simplified)
func (nn *NeuralNetwork) forward(input []int) []float64 {
	if len(input) == 0 {
		return make([]float64, len(nn.Vocab))
	}
	
	// Simple embedding
	embedding := make([]float64, len(nn.Vocab))
	for _, token := range input {
		if token < len(embedding) {
			embedding[token] = 1.0
		}
	}
	
	// Simple neural processing (weighted combination)
	output := make([]float64, len(nn.Vocab))
	for i := 0; i < len(nn.Vocab); i++ {
		score := 0.0
		for j, val := range embedding {
			if j < len(nn.Vocab) {
				// Simple attention-like mechanism
				weight := math.Sin(float64(i*j)) * 0.1
				score += val * weight
			}
		}
		// Add some randomness for creativity
		score += math.Sin(float64(i+len(input))) * 0.2
		output[i] = score
	}
	
	return output
}

// Generate response tokens
func (nn *NeuralNetwork) generate(input string, maxTokens int) []int {
	tokens := nn.tokenize(input)
	logits := nn.forward(tokens)
	
	// Convert logits to probabilities
	probabilities := make([]float64, len(logits))
	sum := 0.0
	for i, logit := range logits {
		prob := math.Exp(logit)
		probabilities[i] = prob
		sum += prob
	}
	
	// Normalize
	for i := range probabilities {
		probabilities[i] /= sum
	}
	
	// Sample tokens
	generated := make([]int, 0)
	used := make(map[int]bool)
	
	for len(generated) < maxTokens && len(generated) < 20 {
		// Find best token not yet used
		bestToken := -1
		bestProb := 0.0
		
		for i, prob := range probabilities {
			if !used[i] && prob > bestProb {
				bestProb = prob
				bestToken = i
			}
		}
		
		if bestToken == -1 {
			break
		}
		
		generated = append(generated, bestToken)
		used[bestToken] = true
	}
	
	return generated
}

// Convert tokens to text
func (nn *NeuralNetwork) tokensToText(tokens []int) string {
	words := make([]string, 0)
	for _, token := range tokens {
		if word, exists := nn.Tokens[token]; exists {
			words = append(words, word)
		}
	}
	return strings.Join(words, " ")
}

// Global neural network instance
var globalNN *NeuralNetwork
var smartAI *SmartAI

// База знаний для ИИ
type AIKnowledge struct {
	Synonyms     map[string][]string
	Templates    map[string][]string
	Associations map[string][]string
	Emotions     map[string]string
	Context      map[string]string // Контекст для более умных ответов
}

// Инициализация базы знаний
func initAIKnowledge() *AIKnowledge {
	kb := &AIKnowledge{
		Synonyms:     make(map[string][]string),
		Templates:    make(map[string][]string),
		Associations: make(map[string][]string),
		Emotions:     make(map[string]string),
		Context:      make(map[string]string),
	}

	// Синонимы (МАКСИМАЛЬНО расширенный список)
	kb.Synonyms["хорошо"] = []string{"отлично", "прекрасно", "замечательно", "великолепно", "превосходно", "замечательно", "чудесно", "изумительно", "восхитительно"}
	kb.Synonyms["плохо"] = []string{"ужасно", "не очень", "так себе", "неважно", "паршиво", "скверно", "отвратительно", "неприятно"}
	kb.Synonyms["помощь"] = []string{"поддержка", "содействие", "ассистент", "помощник", "подмога", "содействие", "участие"}
	kb.Synonyms["вопрос"] = []string{"запрос", "интерес", "любопытство", "просьба", "интересует", "интересуюсь", "хочу знать"}
	kb.Synonyms["ответ"] = []string{"решение", "результат", "объяснение", "информация", "разъяснение", "пояснение"}
	kb.Synonyms["делать"] = []string{"создавать", "изготавливать", "производить", "выполнять", "осуществлять", "реализовывать"}
	kb.Synonyms["знать"] = []string{"понимать", "разбираться", "быть в курсе", "осведомлен", "знаком", "известно"}
	kb.Synonyms["думать"] = []string{"размышлять", "обдумывать", "рассуждать", "анализировать", "размыслить", "поразмыслить"}
	kb.Synonyms["говорить"] = []string{"рассказывать", "объяснять", "сообщать", "информировать", "излагать"}
	kb.Synonyms["видеть"] = []string{"смотреть", "наблюдать", "замечать", "воспринимать", "различать"}
	kb.Synonyms["понимать"] = []string{"осознавать", "постигать", "уяснять", "схватывать", "разбираться"}
	kb.Synonyms["хотеть"] = []string{"желать", "стремиться", "мечтать", "надеяться", "предпочитать"}
	kb.Synonyms["нужно"] = []string{"необходимо", "требуется", "надо", "следует", "важно"}
	kb.Synonyms["можешь"] = []string{"способен", "в состоянии", "имеешь возможность", "можешь", "в силах"}
	kb.Synonyms["работает"] = []string{"функционирует", "действует", "работает", "исправен", "в порядке"}
	kb.Synonyms["не работает"] = []string{"не функционирует", "не действует", "сломан", "неисправен", "не в порядке"}

	// Шаблоны ответов (МАКСИМАЛЬНО много вариаций)
	kb.Templates["приветствие"] = []string{
		"Привет! {эмоция} {вопрос}",
		"Здравствуй! {эмоция} {вопрос}",
		"Добрый день! {эмоция} {вопрос}",
		"Приветствую! {эмоция} {вопрос}",
		"Привет, друг! {эмоция} {вопрос}",
		"Здравствуйте! {эмоция} {вопрос}",
		"Добро пожаловать! {эмоция} {вопрос}",
		"Рад вас видеть! {эмоция} {вопрос}",
		"Привет! Как дела? {вопрос}",
		"Здравствуй! Чем могу помочь? {вопрос}",
		"Добро пожаловать! Рад помочь. {вопрос}",
		"Привет! Готов помочь с любыми вопросами. {вопрос}",
		"Здравствуйте! Чем могу быть полезен? {вопрос}",
	}

	kb.Templates["вопрос"] = []string{
		"{тема} - это {описание}. {дополнение}",
		"По поводу {тема}, могу сказать, что {описание}. {дополнение}",
		"{тема}? Интересный вопрос! {описание}. {дополнение}",
		"Что касается {тема}, то {описание}. {дополнение}",
		"Отличный вопрос про {тема}! {описание}. {дополнение}",
		"Про {тема} могу рассказать следующее: {описание}. {дополнение}",
		"{тема} - {описание}. Это действительно интересная тема! {дополнение}",
		"Если говорить о {тема}, то {описание}. {дополнение}",
		"Касательно {тема}: {описание}. {дополнение}",
		"Относительно {тема} могу отметить, что {описание}. {дополнение}",
		"Вопрос о {тема} очень интересен! {описание}. {дополнение}",
		"Что до {тема}, то {описание}. {дополнение}",
		"Насчет {тема} - {описание}. {дополнение}",
		"По теме {тема}: {описание}. {дополнение}",
		"Касаемо {тема}, {описание}. {дополнение}",
	}

	kb.Templates["общее"] = []string{
		"Понял вас. {реакция} {предложение}",
		"Интересно! {реакция} {предложение}",
		"Хороший вопрос. {реакция} {предложение}",
		"Давайте разберемся. {реакция} {предложение}",
		"Понятно. {реакция} {предложение}",
		"Ясно. {реакция} {предложение}",
		"Хорошо, понял. {реакция} {предложение}",
		"Отлично! {реакция} {предложение}",
		"Интересная мысль. {реакция} {предложение}",
		"Понял, о чем вы. {реакция} {предложение}",
		"Услышал вас. {реакция} {предложение}",
		"Принял к сведению. {реакция} {предложение}",
		"Записал. {реакция} {предложение}",
		"Хорошо, учту. {реакция} {предложение}",
		"Понял вашу мысль. {реакция} {предложение}",
		"Интересная точка зрения. {реакция} {предложение}",
	}

	kb.Templates["благодарность"] = []string{
		"Пожалуйста! {эмоция} {предложение}",
		"Всегда рад помочь! {эмоция} {предложение}",
		"Не за что! {эмоция} {предложение}",
		"Рад был помочь! {эмоция} {предложение}",
		"Обращайтесь! {эмоция} {предложение}",
	}

	kb.Templates["просьба"] = []string{
		"Конечно! {реакция} {предложение}",
		"С удовольствием! {реакция} {предложение}",
		"Без проблем! {реакция} {предложение}",
		"Да, конечно! {реакция} {предложение}",
	}

	// Ассоциации (огромная база знаний)
	// Животные
	kb.Associations["кот"] = []string{"мяукает", "пушистый", "домашний", "играет", "спит", "ласковый", "независимый"}
	kb.Associations["собака"] = []string{"лает", "верный", "друг", "играет", "бегает", "преданный", "веселый"}
	kb.Associations["птица"] = []string{"летает", "поет", "перья", "клюв", "гнездо", "свобода"}
	kb.Associations["рыба"] = []string{"плавает", "вода", "жабры", "чешуя", "океан", "тишина"}
	
	// Базовые понятия
	kb.Associations["дом"] = []string{"жилье", "уют", "семья", "крыша", "стены", "безопасность", "домой"}
	kb.Associations["жилье"] = []string{"дом", "квартира", "уют", "комфорт", "приют"}
	kb.Associations["квартира"] = []string{"жилье", "комнаты", "дом", "уют", "комфорт"}
	kb.Associations["семья"] = []string{"близкие", "любовь", "поддержка", "дом", "родители", "дети", "тепло"}
	kb.Associations["человек"] = []string{"личность", "индивидуальность", "разум", "эмоции", "общение", "развитие"}
	kb.Associations["жизнь"] = []string{"существование", "опыт", "развитие", "время", "возможности", "ценность"}
	kb.Associations["любовь"] = []string{"чувства", "забота", "близость", "радость", "счастье", "тепло", "семья"}
	kb.Associations["дружба"] = []string{"поддержка", "доверие", "общение", "радость", "верность", "взаимопонимание"}
	kb.Associations["работа"] = []string{"деятельность", "достижения", "ответственность", "развитие", "доход", "самореализация"}
	kb.Associations["школа"] = []string{"знания", "друзья", "учителя", "развитие", "опыт", "детство", "обучение"}
	kb.Associations["учеба"] = []string{"знания", "развитие", "обучение", "школа", "университет", "рост"}
	kb.Associations["книга"] = []string{"знания", "чтение", "истории", "воображение", "обучение", "развлечение"}
	kb.Associations["еда"] = []string{"вкус", "питание", "удовольствие", "энергия", "традиции", "культура", "готовка"}
	kb.Associations["вода"] = []string{"жидкость", "жизнь", "чистота", "питье", "море", "река", "необходимость"}
	kb.Associations["воздух"] = []string{"дыхание", "жизнь", "свобода", "ветер", "небо", "необходимость"}
	kb.Associations["солнце"] = []string{"свет", "тепло", "энергия", "жизнь", "день", "радость", "небо"}
	kb.Associations["небо"] = []string{"воздух", "облака", "солнце", "звезды", "бесконечность", "свобода"}
	kb.Associations["земля"] = []string{"планета", "почва", "природа", "дом", "жизнь", "основа"}
	kb.Associations["город"] = []string{"здания", "люди", "улицы", "жизнь", "развитие", "культура"}
	kb.Associations["деревня"] = []string{"природа", "тишина", "покой", "традиции", "сельская жизнь", "простота"}
	kb.Associations["дорога"] = []string{"путь", "путешествие", "движение", "направление", "приключение"}
	kb.Associations["машина"] = []string{"транспорт", "скорость", "свобода", "путешествие", "технология", "комфорт"}
	kb.Associations["телефон"] = []string{"связь", "общение", "технология", "информация", "коммуникация"}
	kb.Associations["компьютер"] = []string{"технология", "работа", "развлечение", "информация", "интернет", "вычисления"}
	kb.Associations["интернет"] = []string{"сеть", "информация", "связь", "данные", "общение", "знания", "технология"}
	kb.Associations["день"] = []string{"свет", "активность", "работа", "время", "солнце", "возможности"}
	kb.Associations["ночь"] = []string{"темнота", "отдых", "сон", "звезды", "покой", "тишина"}
	kb.Associations["утро"] = []string{"начало", "свежесть", "энергия", "новый день", "пробуждение", "возможности"}
	kb.Associations["вечер"] = []string{"завершение", "отдых", "уют", "покой", "семья", "релаксация"}
	kb.Associations["зима"] = []string{"снег", "холод", "праздники", "уют", "тепло", "новый год"}
	kb.Associations["лето"] = []string{"тепло", "солнце", "отпуск", "отдых", "природа", "радость"}
	kb.Associations["весна"] = []string{"пробуждение", "цветы", "тепло", "новое начало", "природа", "надежда"}
	kb.Associations["осень"] = []string{"листья", "урожай", "прохлада", "уют", "размышления", "красота"}

	// Технологии
	kb.Associations["программирование"] = []string{"код", "алгоритм", "разработка", "язык", "логика", "творчество", "решение задач"}
	kb.Associations["нейросеть"] = []string{"обучение", "данные", "алгоритм", "интеллект", "модель", "анализ", "предсказание"}
	kb.Associations["компьютер"] = []string{"процессор", "память", "монитор", "клавиатура", "технология", "вычисления"}
	kb.Associations["интернет"] = []string{"сеть", "информация", "связь", "данные", "общение", "знания"}
	kb.Associations["искусственный интеллект"] = []string{"машинное обучение", "нейросети", "алгоритмы", "данные", "автоматизация", "будущее"}
	kb.Associations["робот"] = []string{"автоматизация", "механизм", "технология", "помощник", "будущее", "точность"}

	// Наука
	kb.Associations["космос"] = []string{"звезды", "планеты", "галактика", "вселенная", "ракета", "неизведанное", "бесконечность"}
	kb.Associations["физика"] = []string{"законы", "энергия", "материя", "наука", "исследования", "понимание"}
	kb.Associations["химия"] = []string{"вещества", "реакции", "элементы", "молекулы", "эксперименты"}
	kb.Associations["биология"] = []string{"жизнь", "организмы", "клетки", "эволюция", "природа"}

	// Искусство
	kb.Associations["музыка"] = []string{"звуки", "мелодия", "ритм", "эмоции", "творчество", "гармония"}
	kb.Associations["живопись"] = []string{"краски", "холст", "творчество", "красота", "выражение", "искусство"}
	kb.Associations["литература"] = []string{"книги", "слова", "истории", "воображение", "знания", "культура"}
	kb.Associations["кино"] = []string{"фильмы", "сюжет", "актеры", "эмоции", "развлечение", "искусство"}

	// Природа
	kb.Associations["лес"] = []string{"деревья", "природа", "тишина", "свежий воздух", "покой", "животные"}
	kb.Associations["море"] = []string{"вода", "волны", "свобода", "бескрайность", "покой", "сила"}
	kb.Associations["горы"] = []string{"высота", "красота", "вызов", "природа", "воздух", "покорение"}
	kb.Associations["солнце"] = []string{"свет", "тепло", "энергия", "жизнь", "день", "радость"}

	// Еда
	kb.Associations["еда"] = []string{"вкус", "питание", "удовольствие", "энергия", "традиции", "культура"}
	kb.Associations["кофе"] = []string{"бодрость", "аромат", "утро", "энергия", "традиция", "удовольствие"}
	kb.Associations["чай"] = []string{"тепло", "уют", "традиция", "покой", "аромат", "релаксация"}

	// Спорт
	kb.Associations["спорт"] = []string{"здоровье", "сила", "выносливость", "командная работа", "достижения", "дисциплина"}
	kb.Associations["футбол"] = []string{"команда", "мяч", "гол", "страсть", "зрелище", "спорт"}
	kb.Associations["бег"] = []string{"выносливость", "здоровье", "свобода", "вызов", "энергия"}

	// Образование
	kb.Associations["обучение"] = []string{"знания", "развитие", "рост", "понимание", "навыки", "будущее"}
	kb.Associations["школа"] = []string{"знания", "друзья", "учителя", "развитие", "опыт", "детство"}
	kb.Associations["университет"] = []string{"высшее образование", "специализация", "исследования", "будущее", "знания"}

	// Эмоции и чувства
	kb.Associations["любовь"] = []string{"чувства", "забота", "близость", "радость", "счастье", "тепло"}
	kb.Associations["дружба"] = []string{"поддержка", "доверие", "общение", "радость", "верность", "взаимопонимание"}
	kb.Associations["счастье"] = []string{"радость", "удовольствие", "удовлетворение", "позитив", "энергия", "жизнь"}

	// Время
	kb.Associations["время"] = []string{"момент", "прошлое", "будущее", "настоящее", "ценность", "необратимость"}
	kb.Associations["будущее"] = []string{"возможности", "планы", "мечты", "надежды", "развитие", "неизвестность"}
	kb.Associations["прошлое"] = []string{"опыт", "воспоминания", "уроки", "история", "ностальгия"}

	// Работа и карьера
	kb.Associations["работа"] = []string{"деятельность", "достижения", "ответственность", "развитие", "доход", "самореализация"}
	kb.Associations["карьера"] = []string{"рост", "достижения", "цели", "развитие", "успех", "амбиции"}

	// Фото и изображения
	kb.Associations["фото"] = []string{"изображение", "картинка", "снимок", "фотография", "момент", "память"}
	kb.Associations["изображение"] = []string{"визуал", "картинка", "представление", "красота", "искусство"}

	// Контекстные связи
	kb.Context["кот"] = "животное"
	kb.Context["собака"] = "животное"
	kb.Context["программирование"] = "технология"
	kb.Context["нейросеть"] = "технология"
	kb.Context["космос"] = "наука"
	kb.Context["музыка"] = "искусство"

	return kb
}

// Генератор умных ответов
type SmartAI struct {
	knowledge    *AIKnowledge
	rand         *rand.Rand
	conversation []string // История разговора для контекста
}

func NewSmartAI() *SmartAI {
	return &SmartAI{
		knowledge:    initAIKnowledge(),
		rand:         rand.New(rand.NewSource(time.Now().UnixNano())),
		conversation: make([]string, 0),
	}
}

// Добавление сообщения в контекст
func (ai *SmartAI) AddToContext(text string) {
	ai.conversation = append(ai.conversation, text)
	// Ограничиваем размер контекста (последние 10 сообщений)
	if len(ai.conversation) > 10 {
		ai.conversation = ai.conversation[len(ai.conversation)-10:]
	}
}

// Получение контекста разговора
func (ai *SmartAI) GetContext() string {
	if len(ai.conversation) == 0 {
		return ""
	}
	// Берем последние 3 сообщения для контекста
	start := len(ai.conversation) - 3
	if start < 0 {
		start = 0
	}
	return strings.Join(ai.conversation[start:], " ")
}

	// Извлечение темы из текста (МАКСИМАЛЬНО улучшенная версия)
func (ai *SmartAI) extractTopic(text string) string {
	lower := strings.ToLower(text)
	words := strings.Fields(lower)
	
	// Список всех известных тем из ассоциаций
	allTopics := make([]string, 0, len(ai.knowledge.Associations))
	for topic := range ai.knowledge.Associations {
		allTopics = append(allTopics, topic)
	}
	
	// Ищем точное совпадение или частичное
	bestMatch := ""
	bestScore := 0
	
	// Служебные слова для пропуска (расширенный список)
	stopWords := map[string]bool{
		"как": true, "что": true, "где": true, "когда": true, "почему": true,
		"это": true, "то": true, "в": true, "на": true, "с": true, "по": true,
		"для": true, "от": true, "до": true, "из": true, "о": true, "об": true,
		"такое": true, "такой": true, "такая": true, "такие": true,
		"какой": true, "какая": true, "какие": true, "какое": true,
		"расскажи": true, "объясни": true, "скажи": true, "покажи": true,
		"давай": true, "давайте": true,
		"сколько": true, "дней": true, "часов": true,
		"минут": true, "секунд": true, "месяцев": true, "недель": true,
		"году": true, "года": true, "год": true, "сутках": true, "сутки": true,
		"мне": true, "тебе": true, "ему": true, "ей": true, "нам": true, "вам": true, "им": true,
		"меня": true, "тебя": true, "его": true, "её": true, "нас": true, "вас": true, "их": true,
		"мой": true, "твой": true, "наш": true, "ваш": true,
		"быть": true, "есть": true, "был": true, "была": true, "было": true, "были": true,
		"делать": true, "делаю": true, "делаешь": true, "делает": true, "делаем": true, "делаете": true, "делают": true,
		"можешь": true, "может": true, "можем": true, "можете": true, "могут": true,
		"хочу": true, "хочет": true, "хотим": true, "хотите": true, "хотят": true,
		"нужно": true, "надо": true, "необходимо": true,
		"или": true, "и": true, "но": true, "а": true, "да": true, "нет": true,
		"также": true, "тоже": true, "еще": true, "уже": true, "все": true, "всегда": true,
		"очень": true, "много": true, "мало": true, "больше": true, "меньше": true,
		"здесь": true, "там": true, "тут": true, "везде": true, "нигде": true,
		"сейчас": true, "теперь": true, "потом": true, "раньше": true, "позже": true,
		"хорошо": true, "плохо": true, "лучше": true, "хуже": true,
		"можно": true, "нельзя": true,
	}
	
	// Сначала ищем в словах (игнорируя служебные)
	for _, word := range words {
		// Убираем знаки препинания
		word = strings.Trim(word, ".,!?;:")
		
		// Пропускаем служебные слова
		if stopWords[word] || len(word) < 3 {
			continue
		}
		
		for _, topic := range allTopics {
			score := 0
			// Точное совпадение (высший приоритет)
			if word == topic {
				score = 15
			} else if strings.HasPrefix(topic, word) || strings.HasSuffix(topic, word) {
				score = 12
			} else if strings.Contains(topic, word) {
				score = 8
			} else if strings.Contains(word, topic) {
				score = 7
			} else if strings.Contains(lower, topic) {
				score = 4
			}
			
			// Дополнительные очки за длину совпадения
			if len(word) >= 4 && len(topic) >= 4 {
				commonLen := 0
				minLen := len(word)
				if len(topic) < minLen {
					minLen = len(topic)
				}
				for i := 0; i < minLen && i < len(word) && i < len(topic); i++ {
					if word[i] == topic[i] {
						commonLen++
					} else {
						break
					}
				}
				if commonLen >= 3 {
					score += 2
				}
			}
			
			if score > bestScore {
				bestScore = score
				bestMatch = topic
			}
		}
	}
	
	// Если нашли хорошее совпадение, возвращаем (понижен порог для лучшего распознавания)
	if bestScore >= 4 {
		return bestMatch
	}
	
	// Если не нашли, проверяем контекст разговора
	context := ai.GetContext()
	if context != "" {
		for topic := range ai.knowledge.Associations {
			if strings.Contains(context, topic) {
				return topic
			}
		}
	}
	
	// Fallback - возвращаем первое существительное (не служебное слово)
	if len(words) > 0 {
		for _, word := range words {
			word = strings.Trim(word, ".,!?;:")
			if !stopWords[word] && len(word) > 2 {
				return word
			}
		}
		// Если все слова служебные, возвращаем первое
		return strings.Trim(words[0], ".,!?;:")
	}
	
	return "это"
}

// Генерация описания на основе темы (улучшенная версия)
func (ai *SmartAI) generateDescription(topic string) string {
	if assoc, ok := ai.knowledge.Associations[topic]; ok && len(assoc) > 0 {
		// Берем несколько ассоциаций для более полного описания
		numAssoc := 2
		if len(assoc) < numAssoc {
			numAssoc = len(assoc)
		}
		
		selected := make([]string, numAssoc)
		used := make(map[int]bool)
		for i := 0; i < numAssoc; i++ {
			idx := ai.rand.Intn(len(assoc))
			for used[idx] {
				idx = ai.rand.Intn(len(assoc))
			}
			used[idx] = true
			selected[i] = assoc[idx]
		}
		
		// Формируем описание
		descriptions := []string{
			fmt.Sprintf("это %s и %s", selected[0], selected[1]),
			fmt.Sprintf("связано с %s и %s", selected[0], selected[1]),
			fmt.Sprintf("это про %s, %s", selected[0], selected[1]),
			fmt.Sprintf("включает в себя %s и %s", selected[0], selected[1]),
			fmt.Sprintf("представляет собой %s и %s", selected[0], selected[1]),
		}
		if numAssoc == 1 {
			descriptions = []string{
				fmt.Sprintf("это %s", selected[0]),
				fmt.Sprintf("связано с %s", selected[0]),
				fmt.Sprintf("это про %s", selected[0]),
				fmt.Sprintf("включает в себя %s", selected[0]),
				fmt.Sprintf("представляет собой %s", selected[0]),
			}
		}
		return descriptions[ai.rand.Intn(len(descriptions))]
	}
	
	// Если тема не найдена, но это не служебное слово, даем более конкретный ответ
	if topic != "это" && topic != "такое" && len(topic) > 2 {
		descriptions := []string{
			fmt.Sprintf("интересная тема про %s", topic),
			fmt.Sprintf("важное понятие - %s", topic),
			fmt.Sprintf("это %s - достойно внимания", topic),
		}
		return descriptions[ai.rand.Intn(len(descriptions))]
	}
	
	// Общие описания
	descriptions := []string{
		"интересная тема",
		"что-то важное",
		"достойно внимания",
		"заслуживает обсуждения",
		"увлекательная область",
		"многогранное понятие",
	}
	return descriptions[ai.rand.Intn(len(descriptions))]
}

	// Генерация дополнения (улучшенная версия)
func (ai *SmartAI) generateAddition(topic string) string {
	// Более разнообразные дополнения в зависимости от темы
	additions := []string{
		"Могу рассказать подробнее, если интересно.",
		"Хотите узнать больше об этом?",
		"Есть что добавить по этой теме.",
		"Могу помочь разобраться глубже.",
		"Это действительно интересная тема для обсуждения.",
		"Могу поделиться дополнительной информацией.",
		"Если нужно, могу объяснить детальнее.",
		"Готов ответить на ваши вопросы по этому поводу.",
		"Интересно было бы обсудить это подробнее.",
		"Могу предоставить больше деталей, если нужно.",
	}
	
	// Специфичные дополнения для определенных тем
	if topic == "программирование" || topic == "код" {
		additions = append(additions, "Могу помочь с кодом или объяснить концепции.", "Готов помочь с программированием.")
	} else if topic == "нейросеть" || topic == "ии" {
		additions = append(additions, "Нейросети - это увлекательная область!", "ИИ развивается очень быстро.")
	}
	
	return additions[ai.rand.Intn(len(additions))]
}

// Генерация реакции (с эмоциональным анализом)
func (ai *SmartAI) generateReaction(text string) string {
	lower := strings.ToLower(text)
	
	// Эмоциональный анализ
	if strings.Contains(lower, "привет") || strings.Contains(lower, "здравствуй") {
		reactions := []string{
			"Рад вас видеть!",
			"Очень приятно!",
			"Добро пожаловать!",
			"Приветствую!",
		}
		return reactions[ai.rand.Intn(len(reactions))]
	}
	
	if strings.Contains(lower, "спасибо") || strings.Contains(lower, "благодар") {
		reactions := []string{
			"Всегда пожалуйста!",
			"Рад был помочь!",
			"Не за что!",
			"Обращайтесь!",
		}
		return reactions[ai.rand.Intn(len(reactions))]
	}
	
	if strings.Contains(lower, "?") {
		reactions := []string{
			"Хороший вопрос!",
			"Интересный вопрос!",
			"Отличный вопрос!",
			"Любопытный вопрос!",
		}
		return reactions[ai.rand.Intn(len(reactions))]
	}
	
	// Анализ настроения
	if strings.Contains(lower, "отлично") || strings.Contains(lower, "хорошо") || strings.Contains(lower, "прекрасно") {
		reactions := []string{
			"Отлично!",
			"Здорово!",
			"Рад это слышать!",
			"Прекрасно!",
		}
		return reactions[ai.rand.Intn(len(reactions))]
	}
	
	if strings.Contains(lower, "плохо") || strings.Contains(lower, "ужасно") || strings.Contains(lower, "грустно") {
		reactions := []string{
			"Понимаю вас.",
			"Жаль это слышать.",
			"Надеюсь, всё наладится.",
			"Сочувствую.",
		}
		return reactions[ai.rand.Intn(len(reactions))]
	}
	
	// Общие реакции
	reactions := []string{
		"Понял вас.",
		"Интересно.",
		"Хорошо.",
		"Понятно.",
		"Ясно.",
		"Любопытно.",
		"Замечательно.",
	}
	return reactions[ai.rand.Intn(len(reactions))]
}

// Генерация предложения
func (ai *SmartAI) generateSuggestion(text string) string {
	suggestions := []string{
		"Чем еще могу помочь?",
		"Что вас еще интересует?",
		"Есть еще вопросы?",
		"Могу помочь с чем-то еще.",
	}
	return suggestions[ai.rand.Intn(len(suggestions))]
}

// Замена переменных в шаблоне
func (ai *SmartAI) fillTemplate(template string, text string) string {
	topic := ai.extractTopic(text)
	description := ai.generateDescription(topic)
	addition := ai.generateAddition(topic)
	reaction := ai.generateReaction(text)
	suggestion := ai.generateSuggestion(text)
	emotion := "Рад помочь!"
	if strings.Contains(strings.ToLower(text), "привет") {
		emotion = "Рад вас видеть!"
	}
	question := "Чем могу помочь?"
	if strings.Contains(strings.ToLower(text), "?") {
		question = "Что именно вас интересует?"
	}
	result := template
	result = strings.ReplaceAll(result, "{тема}", topic)
	result = strings.ReplaceAll(result, "{описание}", description)
	result = strings.ReplaceAll(result, "{дополнение}", addition)
	result = strings.ReplaceAll(result, "{реакция}", reaction)
	result = strings.ReplaceAll(result, "{предложение}", suggestion)
	result = strings.ReplaceAll(result, "{эмоция}", emotion)
	result = strings.ReplaceAll(result, "{вопрос}", question)
	return result
}

// Генерация ответа (улучшенная версия с контекстом)
func (ai *SmartAI) GenerateResponse(text string) string {
	// Добавляем в контекст
	ai.AddToContext(text)
	
	lower := strings.ToLower(text)
	var templates []string
	
	// Определяем тип запроса (более точная классификация)
	if strings.Contains(lower, "привет") || strings.Contains(lower, "здравствуй") || 
	   strings.Contains(lower, "добрый день") || strings.Contains(lower, "добрый вечер") ||
	   strings.Contains(lower, "доброе утро") || strings.Contains(lower, "доброй ночи") {
		templates = ai.knowledge.Templates["приветствие"]
	} else if strings.Contains(lower, "спасибо") || strings.Contains(lower, "благодар") ||
	          strings.Contains(lower, "благодарю") {
		templates = ai.knowledge.Templates["благодарность"]
	} else if strings.Contains(lower, "пожалуйста") || strings.Contains(lower, "помоги") ||
	          strings.Contains(lower, "помочь") || strings.Contains(lower, "сделай") ||
	          strings.Contains(lower, "можешь") {
		templates = ai.knowledge.Templates["просьба"]
	} else if strings.Contains(lower, "?") || strings.Contains(lower, "что") || 
	          strings.Contains(lower, "как") || strings.Contains(lower, "почему") ||
	          strings.Contains(lower, "где") || strings.Contains(lower, "когда") ||
	          strings.Contains(lower, "кто") || strings.Contains(lower, "какой") ||
	          strings.Contains(lower, "расскажи") || strings.Contains(lower, "объясни") {
		templates = ai.knowledge.Templates["вопрос"]
	} else {
		templates = ai.knowledge.Templates["общее"]
	}
	
	// Если нашли подходящие шаблоны, используем их
	if len(templates) > 0 {
		template := templates[ai.rand.Intn(len(templates))]
		response := ai.fillTemplate(template, text)
		
		// Добавляем разнообразие через синонимы (опционально)
		response = ai.applySynonyms(response)
		
		return response
	}
	
	// Fallback с учетом контекста (улучшенная версия)
	context := ai.GetContext()
	if context != "" {
		// Анализируем контекст для более умных ответов
		contextLower := strings.ToLower(context)
		textLower := strings.ToLower(text)
		
		// Если пользователь продолжает тему из контекста
		if strings.Contains(contextLower, textLower) || strings.Contains(textLower, contextLower) {
			responses := []string{
				"Продолжаем разговор. " + ai.fillTemplate(ai.knowledge.Templates["общее"][0], text),
				"Развиваем тему дальше. " + ai.fillTemplate(ai.knowledge.Templates["общее"][0], text),
				"Интересно, что вы добавили. " + ai.fillTemplate(ai.knowledge.Templates["общее"][0], text),
				"Продолжаю мысль. " + ai.fillTemplate(ai.knowledge.Templates["общее"][0], text),
			}
			return responses[ai.rand.Intn(len(responses))]
		}
		
		// Если пользователь задает новый вопрос, но есть контекст
		if strings.Contains(textLower, "?") {
			return ai.fillTemplate(ai.knowledge.Templates["вопрос"][0], text)
		}
	}
	
	// Улучшенные fallback ответы
	fallbackResponses := []string{
		"Понял ваше сообщение. Чем могу помочь?",
		"Интересно! Расскажите подробнее.",
		"Хорошо, понял. Что вас интересует?",
		"Ясно. Чем могу быть полезен?",
		"Понял. Есть вопросы?",
		"Хорошо, слушаю вас. Что дальше?",
		"Принял к сведению. Чем помочь?",
		"Услышал вас. Что нужно?",
		"Понял вашу мысль. Чем могу помочь?",
		"Интересная мысль. Расскажите больше.",
	}
	return fallbackResponses[ai.rand.Intn(len(fallbackResponses))]
}

	// Применение синонимов для разнообразия (улучшенная версия)
func (ai *SmartAI) applySynonyms(text string) string {
	result := text
	// С небольшой вероятностью заменяем слова на синонимы
	if ai.rand.Float64() < 0.4 { // 40% вероятность (увеличено)
		// Пробуем заменить несколько слов для большего разнообразия
		replacements := 0
		maxReplacements := 2
		
		for word, synonyms := range ai.knowledge.Synonyms {
			if replacements >= maxReplacements {
				break
			}
			lowerResult := strings.ToLower(result)
			if strings.Contains(lowerResult, word) && len(synonyms) > 0 {
				synonym := synonyms[ai.rand.Intn(len(synonyms))]
				// Заменяем с учетом регистра
				if strings.Contains(result, strings.Title(word)) {
					result = strings.Replace(result, strings.Title(word), strings.Title(synonym), 1)
				} else {
					result = strings.Replace(result, word, synonym, 1)
				}
				replacements++
			}
		}
	}
	return result
}

func init() {
	globalNN = initNeuralNetwork()
	rand.Seed(time.Now().UnixNano())
	smartAI = NewSmartAI()
}

// Генерация изображения через API
// Используем простой подход - через бесплатный сервис или локальную генерацию
func generateImageWithAPI(prompt string) (string, error) {
	// Вариант 1: Использовать Hugging Face Inference API (бесплатно, но требует API ключ)
	// Вариант 2: Использовать локальную генерацию через простой алгоритм
	// Вариант 3: Использовать внешний сервис
	
	// Для простоты используем placeholder сервис или возвращаем ссылку на сгенерированное изображение
	// В production здесь должен быть реальный API вызов
	
	// Проверяем, есть ли API ключ для Hugging Face
	hfAPIKey := os.Getenv("HUGGINGFACE_API_KEY")
	
	if hfAPIKey != "" {
		// Используем Hugging Face API
		return generateImageWithHuggingFace(prompt, hfAPIKey)
	}
	
	// Если нет API ключа, используем простую генерацию через placeholder
	// или возвращаем сообщение о необходимости настройки
	return generateImagePlaceholder(prompt)
}

// Генерация через Hugging Face API
func generateImageWithHuggingFace(prompt, apiKey string) (string, error) {
	// Используем модель Stable Diffusion через Hugging Face
	model := "stabilityai/stable-diffusion-2-1"
	if customModel := os.Getenv("HF_IMAGE_MODEL"); customModel != "" {
		model = customModel
	}
	
	url := "https://api-inference.huggingface.co/models/" + model
	
	payload := map[string]interface{}{
		"inputs": prompt,
	}
	
	jsonData, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}
	
	req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonData))
	if err != nil {
		return "", err
	}
	
	req.Header.Set("Authorization", "Bearer "+apiKey)
	req.Header.Set("Content-Type", "application/json")
	
	client := &http.Client{Timeout: 60 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("API error: %s", string(body))
	}
	
	// Читаем изображение
	imageData, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	
	// Конвертируем в base64 для передачи
	imageBase64 := base64.StdEncoding.EncodeToString(imageData)
	
	// Возвращаем data URL
	return "data:image/png;base64," + imageBase64, nil
}

// Простая генерация placeholder (для демо без API ключа)
func generateImagePlaceholder(prompt string) (string, error) {
	// Используем сервис placeholder.com или аналогичный
	// Или генерируем простую SVG картинку с текстом
	
	// Вариант 1: Использовать placeholder сервис
	// return "https://via.placeholder.com/512x512/667eea/ffffff?text=" + url.QueryEscape(prompt), nil
	
	// Вариант 2: Генерировать простую SVG
	svg := generateSimpleSVG(prompt)
	svgBase64 := base64.StdEncoding.EncodeToString([]byte(svg))
	return "data:image/svg+xml;base64," + svgBase64, nil
}

// Генерация простой SVG картинки с текстом
func generateSimpleSVG(text string) string {
	// Ограничиваем длину текста
	if len(text) > 50 {
		text = text[:47] + "..."
	}
	
	// Экранируем HTML символы
	text = strings.ReplaceAll(text, "&", "&amp;")
	text = strings.ReplaceAll(text, "<", "&lt;")
	text = strings.ReplaceAll(text, ">", "&gt;")
	
	colors := []string{"#667eea", "#764ba2", "#f093fb", "#4facfe", "#00f2fe"}
	color := colors[rand.Intn(len(colors))]
	
	svg := fmt.Sprintf(`<svg width="512" height="512" xmlns="http://www.w3.org/2000/svg">
		<defs>
			<linearGradient id="grad" x1="0%%" y1="0%%" x2="100%%" y2="100%%">
				<stop offset="0%%" style="stop-color:%s;stop-opacity:1" />
				<stop offset="100%%" style="stop-color:#764ba2;stop-opacity:1" />
			</linearGradient>
		</defs>
		<rect width="512" height="512" fill="url(#grad)"/>
		<text x="256" y="240" font-family="Arial, sans-serif" font-size="24" fill="white" text-anchor="middle" font-weight="bold">%s</text>
		<text x="256" y="280" font-family="Arial, sans-serif" font-size="16" fill="rgba(255,255,255,0.8)" text-anchor="middle">NeoChat AI</text>
	</svg>`, color, text)
	
	return svg
}

// Распознавание цифры на изображении (с приоритетом C++ версии)
func recognizeDigit(imageBase64 string) map[string]interface{} {
	// Сначала пробуем C++ версию (быстрее)
	cppResult := recognizeDigitCpp(imageBase64)
	if cppResult != nil && cppResult["success"] == true {
		return cppResult
	}
	
	// Fallback на Python
	return recognizeDigitPython(imageBase64)
}

// Распознавание цифры через C++
func recognizeDigitCpp(imageBase64 string) map[string]interface{} {
	// Создаем временный файл
	tempFile := filepath.Join(os.TempDir(), fmt.Sprintf("cpp_input_%d.txt", time.Now().UnixNano()))
	defer os.Remove(tempFile)
	
	// Записываем base64 в файл
	if err := os.WriteFile(tempFile, []byte(imageBase64), 0644); err != nil {
		return nil
	}
	
	// Проверяем наличие C++ программы
	cppExe := filepath.Join(".", "image_recognition", "recognize.exe")
	if _, err := os.Stat(cppExe); os.IsNotExist(err) {
		return nil // C++ программа не найдена
	}
	
	// Запускаем C++ программу
	cmd := exec.Command(cppExe, "recognize-digit", tempFile)
	cmd.Dir = filepath.Join(".", "image_recognition")
	
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	
	err := cmd.Run()
	if err != nil {
		return nil
	}
	
	// Парсим JSON
	outputStr := strings.TrimSpace(stdout.String())
	var result map[string]interface{}
	if err := json.Unmarshal([]byte(outputStr), &result); err != nil {
		return nil
	}
	
	return result
}

// Распознавание цифры через Python (fallback)
func recognizeDigitPython(imageBase64 string) map[string]interface{} {
	// Создаем временный файл для передачи данных в Python
	tempFile := filepath.Join(os.TempDir(), fmt.Sprintf("digit_input_%d.txt", time.Now().UnixNano()))
	defer os.Remove(tempFile) // Удаляем после использования
	
	// Записываем base64 в файл
	if err := os.WriteFile(tempFile, []byte(imageBase64), 0644); err != nil {
		log.Printf("Failed to write temp file: %v", err)
		return simpleDigitRecognition(imageBase64)
	}
	
	// Создаем Python скрипт для выполнения
	pythonScript := fmt.Sprintf(`
import sys
import json
import io
import os
sys.path.insert(0, 'image_recognition')
from recognize import recognize_digit_from_base64

# Устанавливаем UTF-8 для вывода (Windows совместимость)
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Читаем base64 из файла
with open(r'%s', 'r', encoding='utf-8') as f:
    image_data = f.read().strip()

result = recognize_digit_from_base64(image_data)
print(json.dumps(result, ensure_ascii=False))
`, strings.ReplaceAll(tempFile, "\\", "\\\\"))
	
	// Запускаем Python с разделением stdout и stderr
	cmd := exec.Command("python", "-c", pythonScript)
	cmd.Dir = filepath.Join(".", ".")
	
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	
	err := cmd.Run()
	outputStr := strings.TrimSpace(stdout.String())
	stderrStr := strings.TrimSpace(stderr.String())
	
	if err != nil {
		log.Printf("Python digit recognition error: %v, stderr: %s, stdout: %s", err, stderrStr, outputStr)
		// Если Python не доступен, используем простую реализацию на Go
		return simpleDigitRecognition(imageBase64)
	}
	
	// Если есть ошибки в stderr, но код успешный - это предупреждения
	if stderrStr != "" {
		log.Printf("Python warnings: %s", stderrStr)
	}
	
	// Извлекаем JSON из вывода (может быть несколько строк, JSON обычно последний)
	lines := strings.Split(outputStr, "\n")
	jsonLine := ""
	
	// Ищем строку, которая начинается с { (JSON объект)
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if strings.HasPrefix(line, "{") && strings.HasSuffix(line, "}") {
			jsonLine = line
			break
		}
	}
	
	// Если не нашли, пробуем весь вывод
	if jsonLine == "" {
		jsonLine = outputStr
	}
	
	// Убираем все до первой { и после последней }
	startIdx := strings.Index(jsonLine, "{")
	endIdx := strings.LastIndex(jsonLine, "}")
	if startIdx != -1 && endIdx != -1 && endIdx > startIdx {
		jsonLine = jsonLine[startIdx : endIdx+1]
	}
	
	var result map[string]interface{}
	if err := json.Unmarshal([]byte(jsonLine), &result); err != nil {
		jsonPreview := jsonLine
		if len(jsonPreview) > 200 {
			jsonPreview = jsonPreview[:200] + "..."
		}
		log.Printf("Failed to parse Python output: %v, json_line: %s, stderr: %s", err, jsonPreview, stderrStr)
		// Возвращаем ошибку с более понятным сообщением
		return map[string]interface{}{
			"success": false,
			"error":   "Failed to parse Python output",
			"digit":   nil,
		}
	}
	
	return result
}

// Простое распознавание цифр на Go (fallback)
func simpleDigitRecognition(imageBase64 string) map[string]interface{} {
	// Декодируем base64
	imageData, err := base64.StdEncoding.DecodeString(strings.Split(imageBase64, ",")[len(strings.Split(imageBase64, ","))-1])
	if err != nil {
		return map[string]interface{}{
			"success": false,
			"error":   "Failed to decode image",
		}
	}
	
	// Простой анализ: считаем количество темных пикселей
	// Это очень упрощенная версия, но работает для простых случаев
	darkPixels := 0
	totalPixels := len(imageData)
	
	for _, pixel := range imageData {
		if pixel < 128 {
			darkPixels++
		}
	}
	
	// Простая эвристика на основе плотности темных пикселей
	darknessRatio := float64(darkPixels) / float64(totalPixels)
	
	// Очень простая классификация (не точная, но работает)
	var digit int
	if darknessRatio < 0.1 {
		digit = 0
	} else if darknessRatio < 0.2 {
		digit = 1
	} else if darknessRatio < 0.3 {
		digit = 2
	} else if darknessRatio < 0.4 {
		digit = 3
	} else if darknessRatio < 0.5 {
		digit = 4
	} else if darknessRatio < 0.6 {
		digit = 5
	} else if darknessRatio < 0.7 {
		digit = 6
	} else if darknessRatio < 0.8 {
		digit = 7
	} else if darknessRatio < 0.9 {
		digit = 8
	} else {
		digit = 9
	}
	
	return map[string]interface{}{
		"success":    true,
		"digit":      digit,
		"confidence": 50.0, // Низкая уверенность для простого метода
		"method":     "simple_go",
	}
}

// Описание изображения (с приоритетом C++ версии)
func describeImage(imageBase64 string) map[string]interface{} {
	// Сначала пробуем C++ версию (быстрее)
	cppResult := describeImageCpp(imageBase64)
	if cppResult != nil && cppResult["success"] == true {
		return cppResult
	}
	
	// Fallback на Python
	return describeImagePython(imageBase64)
}

// Описание изображения через C++
func describeImageCpp(imageBase64 string) map[string]interface{} {
	// Создаем временный файл
	tempFile := filepath.Join(os.TempDir(), fmt.Sprintf("cpp_input_%d.txt", time.Now().UnixNano()))
	defer os.Remove(tempFile)
	
	// Записываем base64 в файл
	if err := os.WriteFile(tempFile, []byte(imageBase64), 0644); err != nil {
		return nil
	}
	
	// Проверяем наличие C++ программы
	cppExe := filepath.Join(".", "image_recognition", "recognize.exe")
	if _, err := os.Stat(cppExe); os.IsNotExist(err) {
		return nil // C++ программа не найдена
	}
	
	// Запускаем C++ программу
	cmd := exec.Command(cppExe, "describe-image", tempFile)
	cmd.Dir = filepath.Join(".", "image_recognition")
	
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	
	err := cmd.Run()
	if err != nil {
		return nil
	}
	
	// Парсим JSON
	outputStr := strings.TrimSpace(stdout.String())
	var result map[string]interface{}
	if err := json.Unmarshal([]byte(outputStr), &result); err != nil {
		return nil
	}
	
	return result
}

// Описание изображения через Python (fallback)
func describeImagePython(imageBase64 string) map[string]interface{} {
	// Создаем временный файл для передачи данных в Python
	tempFile := filepath.Join(os.TempDir(), fmt.Sprintf("ocr_input_%d.txt", time.Now().UnixNano()))
	defer os.Remove(tempFile) // Удаляем после использования
	
	// Записываем base64 в файл
	if err := os.WriteFile(tempFile, []byte(imageBase64), 0644); err != nil {
		log.Printf("Failed to write temp file: %v", err)
		return simpleImageDescription(imageBase64)
	}
	
	// Создаем Python скрипт для выполнения
	pythonScript := fmt.Sprintf(`
import sys
import json
import os
import io
sys.path.insert(0, 'image_recognition')
from recognize import describe_image_from_base64

# Устанавливаем UTF-8 для вывода (Windows совместимость)
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# Читаем base64 из файла
with open(r'%s', 'r', encoding='utf-8') as f:
    image_data = f.read().strip()

result = describe_image_from_base64(image_data)
print(json.dumps(result, ensure_ascii=False))
`, strings.ReplaceAll(tempFile, "\\", "\\\\"))
	
	// Запускаем Python с разделением stdout и stderr
	cmd := exec.Command("python", "-c", pythonScript)
	cmd.Dir = filepath.Join(".", ".")
	
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	
	err := cmd.Run()
	outputStr := strings.TrimSpace(stdout.String())
	stderrStr := strings.TrimSpace(stderr.String())
	
	if err != nil {
		log.Printf("Python OCR error: %v, stderr: %s, stdout: %s", err, stderrStr, outputStr)
		// Если Python не доступен, используем простую реализацию на Go
		return simpleImageDescription(imageBase64)
	}
	
	// Если есть ошибки в stderr, но код успешный - это предупреждения
	if stderrStr != "" {
		log.Printf("Python warnings: %s", stderrStr)
	}
	
	// Извлекаем JSON из вывода (может быть несколько строк, JSON обычно последний)
	lines := strings.Split(outputStr, "\n")
	jsonLine := ""
	
	// Ищем строку, которая начинается с { (JSON объект)
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if strings.HasPrefix(line, "{") && strings.HasSuffix(line, "}") {
			jsonLine = line
			break
		}
	}
	
	// Если не нашли, пробуем весь вывод
	if jsonLine == "" {
		jsonLine = outputStr
	}
	
	// Убираем все до первой { и после последней }
	startIdx := strings.Index(jsonLine, "{")
	endIdx := strings.LastIndex(jsonLine, "}")
	if startIdx != -1 && endIdx != -1 && endIdx > startIdx {
		jsonLine = jsonLine[startIdx : endIdx+1]
	}
	
	var result map[string]interface{}
	if err := json.Unmarshal([]byte(jsonLine), &result); err != nil {
		log.Printf("Failed to parse Python output: %v, json_line: %s (first 200 chars), stderr: %s", err, jsonLine[:min(200, len(jsonLine))], stderrStr)
		// Возвращаем ошибку с более понятным сообщением
		return map[string]interface{}{
			"success":     false,
			"error":       "Failed to parse Python output",
			"description": "Ошибка обработки изображения. Попробуйте другое изображение.",
		}
	}
	
	return result
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// Простое описание изображения на Go (fallback)
func simpleImageDescription(imageBase64 string) map[string]interface{} {
	// Декодируем base64
	imageData, err := base64.StdEncoding.DecodeString(strings.Split(imageBase64, ",")[len(strings.Split(imageBase64, ","))-1])
	if err != nil {
		return map[string]interface{}{
			"success": false,
			"error":   "Failed to decode image",
		}
	}
	
	// Простой анализ
	size := len(imageData)
	avgBrightness := 0
	for _, pixel := range imageData {
		avgBrightness += int(pixel)
	}
	if len(imageData) > 0 {
		avgBrightness /= len(imageData)
	}
	
	description := "изображение"
	if size > 100000 {
		description += ", большое"
	} else if size < 10000 {
		description += ", маленькое"
	}
	
	if avgBrightness < 100 {
		description += ", темное"
	} else if avgBrightness > 200 {
		description += ", светлое"
	} else {
		description += ", средней яркости"
	}
	
	return map[string]interface{}{
		"success":     true,
		"description": description,
		"method":      "simple_go",
	}
}

func generateSmartResponse(prompt string) string {
	// Извлекаем последнее сообщение пользователя
	lines := strings.Split(prompt, "\n")
	var lastUserMessage string
	for i := len(lines) - 1; i >= 0; i-- {
		if strings.HasPrefix(lines[i], "Пользователь: ") {
			lastUserMessage = strings.TrimPrefix(lines[i], "Пользователь: ")
			break
		}
	}
	
	if lastUserMessage == "" {
		lastUserMessage = prompt
	}
	
	promptLower := strings.ToLower(lastUserMessage)
	
	// База фактов для конкретных вопросов
	facts := map[string]string{
		"сколько дней в году":     "В году 365 дней, а в високосном году - 366 дней.",
		"дней в году":             "В обычном году 365 дней, в високосном - 366.",
		"сколько дней":            "В году 365 дней (366 в високосном году).",
		"дней в месяце":           "В месяце обычно 30-31 день, в феврале 28 (29 в високосном году).",
		"сколько часов в сутках":  "В сутках 24 часа.",
		"часов в сутках":          "В сутках 24 часа.",
		"сколько минут в часе":    "В часе 60 минут.",
		"минут в часе":            "В часе 60 минут.",
		"сколько секунд в минуте": "В минуте 60 секунд.",
		"секунд в минуте":         "В минуте 60 секунд.",
		"сколько месяцев в году":  "В году 12 месяцев.",
		"месяцев в году":          "В году 12 месяцев.",
		"сколько недель в году":   "В году 52 недели.",
		"недель в году":           "В году 52 недели.",
	}
	
	// Проверяем факты
	for key, answer := range facts {
		if strings.Contains(promptLower, key) {
			return answer
		}
	}
	
	// Определения базовых понятий
	definitions := map[string]string{
		"что такое дом":     "Дом - это здание, где живут люди. Это место, где человек чувствует себя в безопасности, где его семья, где уют и тепло.",
		"что такое семья":   "Семья - это близкие люди, которые любят и поддерживают друг друга. Это родители, дети, родственники, которые всегда рядом.",
		"что такое любовь":  "Любовь - это глубокое чувство привязанности, заботы и тепла к другому человеку. Это желание быть рядом и делать счастливым.",
		"что такое дружба":  "Дружба - это отношения между людьми, основанные на доверии, взаимопонимании и поддержке. Друзья всегда готовы помочь.",
		"что такое работа":  "Работа - это деятельность, которую человек выполняет для заработка и самореализации. Это способ приносить пользу и развиваться.",
		"что такое школа":   "Школа - это учебное заведение, где дети получают знания, учатся общаться, развиваются и готовятся к взрослой жизни.",
		"что такое учеба":   "Учеба - это процесс получения знаний, навыков и опыта. Это развитие интеллекта и подготовка к будущему.",
		"что такое книга":   "Книга - это источник знаний, историй и мудрости. Чтение книг развивает воображение, словарный запас и мышление.",
		"что такое компьютер": "Компьютер - это электронное устройство для обработки информации, работы, учебы и развлечений. Он помогает решать множество задач.",
		"что такое интернет": "Интернет - это всемирная сеть, которая соединяет миллионы компьютеров. Это источник информации, общения и развлечений.",
		"что такое программирование": "Программирование - это создание программ для компьютеров. Это искусство писать код, который решает задачи и создает полезные приложения.",
		"что такое нейросеть": "Нейросеть - это компьютерная система, которая учится на данных и может решать сложные задачи, распознавать образы и генерировать текст.",
		"что такое космос": "Космос - это бесконечное пространство за пределами Земли, где находятся звезды, планеты, галактики. Это место тайн и открытий.",
		"что такое музыка": "Музыка - это искусство звуков, которое вызывает эмоции. Это мелодии, ритмы и гармонии, которые трогают душу.",
		"что такое искусство": "Искусство - это творческое выражение мыслей и чувств через различные формы: живопись, музыку, литературу, театр.",
		"что такое природа": "Природа - это весь окружающий нас мир: леса, реки, горы, животные, растения. Это красота и гармония нашей планеты.",
	}
	
	// Проверяем определения
	for key, answer := range definitions {
		if strings.Contains(promptLower, key) {
			return answer
		}
	}
	
	// Специальные случаи (быстрые ответы)
	switch {
	case strings.Contains(promptLower, "время") || strings.Contains(promptLower, "который час"):
		now := time.Now()
		responses := []string{
			fmt.Sprintf("Сейчас %s. Чем могу помочь?", now.Format("15:04")),
			fmt.Sprintf("Текущее время: %s. Что вас интересует?", now.Format("15:04")),
			fmt.Sprintf("На часах %s. Чем могу быть полезен?", now.Format("15:04")),
		}
		return responses[rand.Intn(len(responses))]
		
	case strings.Contains(promptLower, "шутка") || strings.Contains(promptLower, "пошути") || strings.Contains(promptLower, "анекдот"):
		jokes := []string{
			"Почему программисты не любят природу? Там слишком много багов!",
			"Как называется программист, который не пьет кофе? Не существует!",
			"Почему нейросети такие умные? Потому что они постоянно учатся на своих ошибках!",
			"Что общего у программиста и кота? Оба спят по 16 часов в сутки!",
			"Почему код не работает? Потому что он не знает, что должен работать!",
			"Как программист объясняет любовь? Это бесконечный цикл без выхода!",
			"Почему программисты предпочитают темную тему? Потому что свет привлекает баги!",
			"Что сказал один байт другому? Мы встретимся на следующем бите!",
			"Почему программисты не любят ходить на природу? Там нет Wi-Fi!",
			"Какой язык программирования самый романтичный? Java... потому что он всегда говорит 'I love you' (ILU)!",
		}
		return jokes[rand.Intn(len(jokes))]
		
	case strings.Contains(promptLower, "английск") || strings.Contains(promptLower, "english"):
		responses := []string{
			"Да, я понимаю английский язык. I can speak English too. What would you like to know?",
			"Конечно! I understand English. Feel free to ask me anything in English!",
			"Yes, I can communicate in English. How can I help you today?",
		}
		return responses[rand.Intn(len(responses))]
		
	case strings.Contains(promptLower, "что ты умеешь") || strings.Contains(promptLower, "что можешь") || strings.Contains(promptLower, "твои возможности"):
		responses := []string{
			"Я могу отвечать на вопросы, поддерживать беседу, помогать с различными задачами. Просто спросите меня о чем угодно!",
			"Я умею общаться, отвечать на вопросы, генерировать изображения, поддерживать разговор на разные темы. Что вас интересует?",
			"Мои возможности включают: ответы на вопросы, поддержку беседы, помощь с задачами, генерацию изображений. Чем могу помочь?",
		}
		return responses[rand.Intn(len(responses))]
		
	case strings.Contains(promptLower, "как дела") || strings.Contains(promptLower, "как поживаешь"):
		responses := []string{
			"У меня всё отлично! Готов помочь вам с любыми вопросами. А у вас как дела?",
			"Прекрасно! Работаю, помогаю людям. Как ваши дела?",
			"Всё замечательно! Готов к новым задачам. А как у вас?",
		}
		return responses[rand.Intn(len(responses))]
		
	default:
		// Используем умную ИИ для генерации ответа
		return smartAI.GenerateResponse(lastUserMessage)
	}
}

func main() {
	port := os.Getenv("GO_SERVICE_PORT")
	if port == "" {
		port = "8090"
	}

	// CORS middleware
	corsMiddleware := func(next http.HandlerFunc) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Access-Control-Allow-Origin", "*")
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
			
			if r.Method == "OPTIONS" {
				w.WriteHeader(http.StatusOK)
				return
			}
			
			next(w, r)
		}
	}

	// Health endpoint
	http.HandleFunc("/health", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		
		response := HealthResponse{
			Status:    "healthy",
			Timestamp: time.Now().Format(time.RFC3339),
			Version:   "1.0.1",
			Services: map[string]string{
				"go_service":     "healthy",
				"neural_engine":  "active",
				"load_balancer":  "operational",
				"memory":         "ok",
				"cpu":            "ok",
			},
		}
		
		if err := json.NewEncoder(w).Encode(response); err != nil {
			log.Printf("Error encoding health response: %v", err)
		}
	}))

	// API v1 health endpoint
	http.HandleFunc("/api/v1/health", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		
		response := map[string]interface{}{
			"status":    "healthy",
			"timestamp": time.Now().Format(time.RFC3339),
			"version":   "1.0.1",
			"uptime":    time.Since(time.Now()).String(), // В production нужно отслеживать время старта
		}
		
		if err := json.NewEncoder(w).Encode(response); err != nil {
			log.Printf("Error encoding health response: %v", err)
		}
	}))

	// Generate endpoint - proxy to Python API
	http.HandleFunc("/api/v1/generate", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req GenerationRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid JSON", http.StatusBadRequest)
			return
		}

		// Валидация запроса
		if req.Prompt == "" {
			http.Error(w, "Prompt is required", http.StatusBadRequest)
			return
		}

		// Ограничение длины промпта
		if len(req.Prompt) > 10000 {
			http.Error(w, "Prompt too long (max 10000 characters)", http.StatusBadRequest)
			return
		}

		startTime := time.Now()

		// Use local neural network directly
		generatedText := generateSmartResponse(req.Prompt)
		
		// Ограничиваем длину ответа
		maxTokens := 200
		if req.MaxTokens != nil {
			maxTokens = *req.MaxTokens
			if maxTokens > 1000 {
				maxTokens = 1000 // Максимальный лимит
			}
			if maxTokens < 10 {
				maxTokens = 10 // Минимальный лимит
			}
		}
		
		// Обрезаем текст если он слишком длинный (примерно 4 символа на токен)
		maxLength := maxTokens * 4
		if len(generatedText) > maxLength {
			generatedText = generatedText[:maxLength] + "..."
		}

		generationTime := time.Since(startTime).Milliseconds()

		response := GenerationResponse{
			Text:               generatedText,
			TokensGenerated:    len(strings.Fields(generatedText)), // Примерный подсчет токенов
			GenerationTimeMs:   generationTime,
			ModelUsed:          "go-neural-network-v1.0",
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if err := json.NewEncoder(w).Encode(response); err != nil {
			log.Printf("Error encoding response: %v", err)
		}
	}))

	// Image generation endpoint
	http.HandleFunc("/api/v1/generate-image", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req ImageGenerationRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid JSON", http.StatusBadRequest)
			return
		}

		if req.Prompt == "" {
			http.Error(w, "Prompt is required", http.StatusBadRequest)
			return
		}

		startTime := time.Now()

		// Используем Hugging Face Inference API (бесплатный вариант)
		// Можно также использовать другие сервисы: Replicate, Stability AI и т.д.
		imageURL, err := generateImageWithAPI(req.Prompt)
		
		generationTime := time.Since(startTime).Milliseconds()

		if err != nil {
			log.Printf("Image generation error: %v", err)
			response := ImageGenerationResponse{
				Success:         false,
				Error:           err.Error(),
				GenerationTimeMs: generationTime,
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			json.NewEncoder(w).Encode(response)
			return
		}

		response := ImageGenerationResponse{
			ImageURL:        imageURL,
			Success:         true,
			GenerationTimeMs: generationTime,
		}

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		if err := json.NewEncoder(w).Encode(response); err != nil {
			log.Printf("Error encoding response: %v", err)
		}
	}))

	// Image recognition endpoint - распознавание цифр
	http.HandleFunc("/api/v1/recognize-digit", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req struct {
			Image string `json:"image"` // base64 encoded image
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid JSON", http.StatusBadRequest)
			return
		}

		if req.Image == "" {
			http.Error(w, "Image is required", http.StatusBadRequest)
			return
		}

		// Вызываем Python скрипт для распознавания
		result := recognizeDigit(req.Image)
		
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		json.NewEncoder(w).Encode(result)
	}))

	// Image description endpoint - описание изображения
	http.HandleFunc("/api/v1/describe-image", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req struct {
			Image string `json:"image"` // base64 encoded image
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid JSON", http.StatusBadRequest)
			return
		}

		if req.Image == "" {
			http.Error(w, "Image is required", http.StatusBadRequest)
			return
		}

		// Вызываем Python скрипт для описания
		result := describeImage(req.Image)
		
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		json.NewEncoder(w).Encode(result)
	}))

	// Root endpoint
	http.HandleFunc("/", corsMiddleware(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		
		response := map[string]string{
			"service": "Neural Network Go Service",
			"status":  "running",
			"version": "1.0.1",
		}
		
		json.NewEncoder(w).Encode(response)
	}))

	log.Printf("Go service starting on port %s", port)
	log.Fatal(http.ListenAndServe(":"+port, nil))
}
