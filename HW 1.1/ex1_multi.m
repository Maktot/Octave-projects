%% Initialization

%% ================ Part 1: Feature Normalization ================

%% Clear and Close Figures
clear ; close all; clc

fprintf('Загружаем данные ...\n');

%% Load Data
data = load('ex1data2.txt');
X = data(:, 1:2);
y = data(:, 3);
m = length(y);

% Print out some data points
fprintf('Первые 10 примеров из обучающей выборки: \n');
fprintf(' x = [%.0f %.0f], y = %.0f \n', [X(1:10,:) y(1:10,:)]');

fprintf('Нажмитие Enter, чтобы продолжить.\n');
pause;

% Scale features and set them to zero mean
fprintf('Нормализуем признаки ...\n');

[X mu sigma] = featureNormalize(X);

% Add intercept term to X
X = [ones(m, 1) X];


%% ================ Part 2: Gradient Descent ================

fprintf('Проводим градиентный спуск ...\n');

% Choose some alpha value
alpha = 0.01;
num_iters = 400;

% Init Theta and Run Gradient Descent
theta = zeros(3, 1);
[theta, J_history] = gradientDescentMulti(X, y, theta, alpha, num_iters);

% Plot the convergence graph
figure;
plot(1:numel(J_history), J_history, '-b', 'LineWidth', 2);
xlabel('Количество итераций');
ylabel('Стоимость J');
title('Сходимость градиентного спуска');
grid on;

% Display gradient descent's result
fprintf('Theta, вычисленное градиентным спуском: \n');
fprintf(' %f \n', theta);
fprintf('\n');

% ====================== НАЧАЛО ВАШЕГО КОДА ======================
% Прогноз стоимости дома с площадью 1650 кв.м. и тремя спальнями

% Важно: нужно нормализовать признаки с теми же mu и sigma,
% которые использовались при обучении.
x = [1650, 3];
x_norm = (x - mu) ./ sigma;
x_norm = [1, x_norm];   % добавляем единицу для theta_0

price = x_norm * theta; % прогноз
% ====================== КОНЕЦ ВАШЕГО КОДА ======================

fprintf(['Прогнозируемая стоимость дома с площадью 1650 кв.м. и тремя спальнями ' ...
         '(используя градиентный спуск):\n $%f\n'], price);

fprintf('Нажмитие Enter, чтобы продолжить.\n');
pause;

%% ================ Part 3: Normal Equations ================

fprintf('Решаем с помощью нормального уравнения...\n');

%% Load Data
data = csvread('ex1data2.txt');
X = data(:, 1:2);
y = data(:, 3);
m = length(y);

% Add intercept term to X
X = [ones(m, 1) X];

% Calculate the parameters from the normal equation
theta = normalEqn(X, y);

% Display normal equation's result
fprintf('Theta, вычисленное с помощью нормального уравнения: \n');
fprintf(' %f \n', theta);
fprintf('\n');

% ====================== НАЧАЛО ВАШЕГО КОДА ======================
% Прогноз стоимости дома с площадью 1650 кв.м. и тремя спальнями
% Здесь НЕ требуется нормализация (все признаки в исходном масштабе).
x = [1, 1650, 3];
price = x * theta;
% ====================== КОНЕЦ ВАШЕГО КОДА ======================

fprintf(['Прогнозируемая стоимость дома с площадью 1650 кв.м. и тремя спальнями ' ...
         '(с помощью нормального уравнения):\n $%f\n'], price);

