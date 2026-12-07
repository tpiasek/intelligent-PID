
function results = run_tests()

    % Lokalizacja projektu i testow
    projectDir = fileparts(mfilename('fullpath'));
    originalDir = pwd;

    cleanup = onCleanup(@() cd(originalDir));

    cd(projectDir);
    addpath(projectDir);

    testDir = fullfile(projectDir, 'testy');

    % Uruchomienie wszystkich testow
    fprintf('\n====================================\n');
    fprintf(' TESTY PROJEKTU MATLAB/SIMULINK\n');
    fprintf('====================================\n\n');

    results = runtests(testDir);

    % Szczegolowe wyniki
    disp(table(results));

    % Podsumowanie
    N_total = numel(results);
    N_passed = sum([results.Passed]);
    N_failed = sum([results.Failed]);
    N_incomplete = sum([results.Incomplete]);

    fprintf('\n====================================\n');
    fprintf(' PODSUMOWANIE TESTOW\n');
    fprintf('====================================\n');

    fprintf('Liczba testow:   %d\n', N_total);
    fprintf('Zaliczone:       %d\n', N_passed);
    fprintf('Niezaliczone:    %d\n', N_failed);
    fprintf('Nieukonczone:    %d\n', N_incomplete);
    fprintf('Skutecznosc:     %.2f %%\n', ...
        100*N_passed/N_total);

    if N_total == 39 && all([results.Passed])
        fprintf('\nWszystkie testy zakonczone poprawnie.\n');
    else
        error('Nie wszystkie oczekiwane testy zostaly zaliczone.');
    end
end
