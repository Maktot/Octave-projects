function plotData(X, y)
%PLOTDATA Рисует выборку X и y
pos = find(y == 1);
neg = find(y == 0);
% Создаем новый холст
figure; hold on;

% ====================== НАЧАЛО ВАШЕГО КОДА ======================
plot(X(pos,1), X(pos,2), 'k+', 'LineWidth', 2, 'MarkerSize', 7);
plot(X(neg,1), X(neg,2), 'ko', 'MarkerFaceColor', 'y', 'MarkerSize', 7);

xlabel('Exam 1 score');
ylabel('Exam 2 score');
legend('Admitted', 'Not admitted');





% ====================== КОНЕЦ ВАШЕГО КОДА ======================



hold off;

end
