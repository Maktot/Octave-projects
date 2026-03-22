function [J grad] = nnCostFunction(nn_params, ...
                                   input_layer_size, ...
                                   hidden_layer_size, ...
                                   num_labels, ...
                                   X, y, lambda)
%NNCOSTFUNCTION Вычисляет значение функции стоимости двухслойной нейронной сети

% Преобразуем "развернутый" вектор параметров сети nn_params обратно в матрицы весов Theta1 и Theta2
Theta1 = reshape(nn_params(1:hidden_layer_size * (input_layer_size + 1)), ...
                 hidden_layer_size, (input_layer_size + 1));

Theta2 = reshape(nn_params((1 + (hidden_layer_size * (input_layer_size + 1))):end), ...
                 num_labels, (hidden_layer_size + 1));

% Инициализация полезных переменных
m = size(X, 1);

% Вы должны вернуть корректные значения следующих переменных
J = 0;
Theta1_grad = zeros(size(Theta1));
Theta2_grad = zeros(size(Theta2));

% ====================== НАЧАЛО ВАШЕГО КОДА ======================
 % Прямое распространение
 a1 = [ones(m, 1) X];
z2 = a1 * Theta1';
a2 = [ones(m, 1) sigmoid(z2)];
z3 = a2 * Theta2';
a3 = sigmoid(z3); % гипотеза h_theta(x)

% Перекодировка y в бинарные векторы (One-hot)
y_matrix = eye(num_labels)(y,:);

% Функция стоимости без регуляризации
J = (1/m) * sum(sum(-y_matrix .* log(a3) - (1 - y_matrix) .* log(1 - a3)));

% Добавляем регуляризацию (не включаем bias столбцы)
reg = (lambda / (2 * m)) * ...
      (sum(sum(Theta1(:, 2:end).^2)) + sum(sum(Theta2(:, 2:end).^2)));

J = J + reg;

% Инициализация дельт
Delta1 = zeros(size(Theta1));
Delta2 = zeros(size(Theta2));

for t = 1:m
    % ======= Шаг 1: прямое распространение =======
    a1t = [1; X(t,:)'];
    z2t = Theta1 * a1t;
    a2t = [1; sigmoid(z2t)];
    z3t = Theta2 * a2t;
    a3t = sigmoid(z3t);

    % ======= Шаг 2: ошибка выходного слоя =======
    y_t = y_matrix(t,:)';
    delta3 = a3t - y_t;

    % ======= Шаг 3: ошибка скрытого слоя =======
    delta2 = (Theta2' * delta3) .* [1; sigmoidGradient(z2t)];
    delta2 = delta2(2:end); % убираем bias

    % ======= Шаг 4: аккумулируем =======
    Delta1 = Delta1 + delta2 * a1t';
    Delta2 = Delta2 + delta3 * a2t';
end

% ======= Шаг 5: усредняем =======
Theta1_grad = Delta1 / m;
Theta2_grad = Delta2 / m;

Theta1_grad(:, 2:end) = Theta1_grad(:, 2:end) + ...
                        (lambda / m) * Theta1(:, 2:end);

Theta2_grad(:, 2:end) = Theta2_grad(:, 2:end) + ...
                        (lambda / m) * Theta2(:, 2:end);


% ====================== КОНЕЦ ВАШЕГО КОДА ======================

% Разворачиваем вектор градиента
grad = [Theta1_grad(:) ; Theta2_grad(:)];


end
