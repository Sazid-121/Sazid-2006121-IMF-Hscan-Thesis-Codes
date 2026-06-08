%% Save B-mode images from OASBUD RF into benign/malignant folders

clc; clear; close all;

%% Paths
mat_files_dir = 'D:\Thesis\DSP-LAB\OASBUD dataset';
out_root = 'D:\Thesis 2\My Hscan Code\Images\B-mode_50dB';

assert(exist(mat_files_dir,'dir')==7, 'MAT folder path is invalid.');

mat_files = dir(fullfile(mat_files_dir, '*.mat'));
assert(~isempty(mat_files), 'No .mat files found.');

%% Settings
DR = 50;
out_size = [512 512];
rf_fields = {'rf1','rf2'};

%% Create output folders
benign_dir = fullfile(out_root, 'benign');
malignant_dir = fullfile(out_root, 'malignant');

if ~exist(benign_dir, 'dir'), mkdir(benign_dir); end
if ~exist(malignant_dir, 'dir'), mkdir(malignant_dir); end

%% Process all .mat files
for f = 1:length(mat_files)

    matFilePath = fullfile(mat_files_dir, mat_files(f).name);
    S = load(matFilePath);

    assert(isfield(S,'data'), 'Loaded .mat does not contain data struct.');

    for case_idx = 1:numel(S.data)

        %% Get case ID
        if isfield(S.data(case_idx), 'id')
            case_id = char(S.data(case_idx).id);
        else
            case_id = sprintf('case%03d', case_idx);
        end

        %% Get class
        class_value = S.data(case_idx).('class');

        if class_value == 0
            save_dir = benign_dir;
            class_label = 'benign';
        elseif class_value == 1
            save_dir = malignant_dir;
            class_label = 'malignant';
        else
            warning('Unknown class for case %d. Skipping.', case_idx);
            continue;
        end

        %% Process rf1 and rf2
        for r = 1:length(rf_fields)

            rf_name = rf_fields{r};

            if ~isfield(S.data(case_idx), rf_name)
                continue;
            end

            rf = double(S.data(case_idx).(rf_name));

            %% Envelope detection
            env = abs(hilbert(rf));
            env(env == 0) = eps;

            %% Log compression with 50 dB dynamic range
            env_db = 20 * log10(env);
            env_db = env_db - max(env_db(:));
            env_db = max(env_db, -DR);

            %% Normalize to [0, 1]
            bmode = (env_db + DR) / DR;

            %% Resize
            bmode_resized = imresize(bmode, out_size);

            %% Save
            out_name = sprintf('%03d_%s_%s_%s_DR%d.png', ...
                case_idx, case_id, rf_name, class_label, DR);

            out_path = fullfile(save_dir, out_name);

            imwrite(bmode_resized, out_path);

            fprintf('Saved: %s\n', out_path);
        end
    end
end

disp('Done: All B-mode images saved.');