function [C, sigma] = dataset3Params(X, y, Xval, yval)
%DATASET3PARAMS возвращает ваши значения параметров C и sigma для части 3 упражнения

% Вы должны заменить следующие значения на найденные вами оптимальные
C = 1;
sigma = 0.3;

% ====================== НАЧАЛО ВАШЕГО КОДА ======================
% Инструкции: Напишите код, который находит оптимальные значения параметров C и sigma
%               После того как код отработает и найдет нужные значения, вы можете его
%               закомментировать и вставить найденные значения в строки 5 и 6 данного файла
%               Вы можете использовать функцию svmPredict для получения прогноза от SVM
%               на валидационной выборке. Например, вызов
%                   predictions = svmPredict(model, Xval);
%               вернет результаты классификации на валидационной выборке.
%
%  Замечание: Вы можете вычислить ошибку прогноза с помощью формулы
%        mean(double(predictions ~= yval))
%
% Возможные значения
vals = [0.01 0.03 0.1 0.3 1 3 10 30];

best_error = inf;

for C_test = vals
    for sigma_test = vals
        model = svmTrain(X, y, C_test, ...
            @(x1, x2) gaussianKernel(x1, x2, sigma_test));

        predictions = svmPredict(model, Xval);
        err = mean(double(predictions ~= yval));

       if err < best_error
            best_error = err;
            C = C_test;
            sigma = sigma_test;
        end
    end
end


% ====================== КОНЕЦ ВАШЕГО КОДА ======================

end
