using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

// [추가] 동작 분류 결과를 화면에 겹쳐 보여 주는 패널.
//  - 뼈대 CSV(xxx_post.csv 또는 xxx_raw.csv)와 짝이 되는 예측 CSV(xxx_pred.csv)를 predFolder에서 찾아 읽는다.
//  - pred.csv 열: frame,time_s,pred,conf,p_approach,p_full,p_half,p_putt,video_pred,truth  (Python: scripts/make_demo_files.py)
//  - 프레임별 예측 = 그 프레임을 포함하는 창들의 확률 평균. 잘라낸 준비 구간은 예측이 비어 있다.
//  - 모델 입력에는 영향을 주지 않는 표시 전용 코드.
public class ActionLabelOverlay : MonoBehaviour
{
    public BlazeDataExtraction player;          // 재생 중인 BlazeDataExtraction (Frame을 읽어 옴)
    public string predFolder = "";              // xxx_pred.csv가 들어 있는 폴더 (예: final_project/data/demo/test2)
    public bool showTruth = true;               // 정답 라벨도 함께 표시
    public float uiScale = 1.0f;

    static readonly string[] Names = { "approach", "full", "half", "putt" };
    static readonly Color[] Colors = {
        new Color(0.30f, 0.69f, 0.31f),   // approach 초록
        new Color(0.90f, 0.30f, 0.24f),   // full 빨강
        new Color(1.00f, 0.65f, 0.15f),   // half 주황
        new Color(0.25f, 0.55f, 0.95f),   // putt 파랑
    };
    static readonly Color NoPred = new Color(0.45f, 0.45f, 0.45f);

    class Row { public float time; public int pred = -1; public float conf; public float[] p = new float[4]; }

    string loadedFor = "";
    string status = "";
    List<Row> rows = new List<Row>();
    string videoPred = "", truth = "";
    Texture2D timeline;
    GUIStyle big, mid, small;

    static int IndexOf(string name)
    {
        for (int i = 0; i < Names.Length; i++) if (Names[i] == name) return i;
        return -1;
    }

    static float F(string s)
    {
        float v;
        return float.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out v) ? v : 0f;
    }

    void LoadFor(string motionPath)
    {
        loadedFor = motionPath;
        rows.Clear(); videoPred = ""; truth = ""; timeline = null;
        if (string.IsNullOrEmpty(motionPath)) { status = "뼈대 CSV를 먼저 고르세요"; return; }

        string stem = Path.GetFileNameWithoutExtension(motionPath);
        foreach (string suffix in new[] { "_post", "_raw" })
            if (stem.EndsWith(suffix)) { stem = stem.Substring(0, stem.Length - suffix.Length); break; }
        string predPath = Path.Combine(predFolder, stem + "_pred.csv");
        if (!File.Exists(predPath)) { status = "예측 CSV 없음: " + predPath; return; }

        string[] lines = File.ReadAllLines(predPath);
        for (int i = 1; i < lines.Length; i++)
        {
            string[] v = lines[i].Trim().Split(',');
            if (v.Length < 10) continue;
            Row r = new Row();
            r.time = F(v[1]);
            r.pred = IndexOf(v[2]);
            r.conf = F(v[3]);
            for (int k = 0; k < 4; k++) r.p[k] = F(v[4 + k]);
            videoPred = v[8]; truth = v[9];
            rows.Add(r);
        }
        status = rows.Count > 0 ? "" : "예측 CSV가 비어 있음: " + predPath;

        if (rows.Count > 0)
        {
            timeline = new Texture2D(rows.Count, 1, TextureFormat.RGBA32, false);
            timeline.filterMode = FilterMode.Point;
            timeline.wrapMode = TextureWrapMode.Clamp;
            for (int i = 0; i < rows.Count; i++)
                timeline.SetPixel(i, 0, rows[i].pred >= 0 ? Colors[rows[i].pred] : NoPred);
            timeline.Apply();
        }
    }

    void Fill(Rect r, Color c)
    {
        Color old = GUI.color; GUI.color = c;
        GUI.DrawTexture(r, Texture2D.whiteTexture);
        GUI.color = old;
    }

    void OnGUI()
    {
        if (player == null || player._BlazeMotionData == null) return;
        string path = player._BlazeMotionData.SelectedFilePath;
        if (path != loadedFor) LoadFor(path);

        if (big == null)
        {
            big = new GUIStyle(GUI.skin.label) { fontSize = 34, fontStyle = FontStyle.Bold };
            mid = new GUIStyle(GUI.skin.label) { fontSize = 18 };
            small = new GUIStyle(GUI.skin.label) { fontSize = 13 };
        }

        Matrix4x4 oldM = GUI.matrix;
        GUI.matrix = Matrix4x4.Scale(new Vector3(uiScale, uiScale, 1f));
        float W = 360f, x0 = 16f, y = 16f;
        Fill(new Rect(x0 - 8, y - 8, W + 16, 290), new Color(0f, 0f, 0f, 0.62f));

        if (status != "") { GUI.Label(new Rect(x0, y, W, 60), status, small); GUI.matrix = oldM; return; }

        if (rows.Count == 0) { GUI.matrix = oldM; return; }   // 예측 파일을 아직 못 읽은 순간 (범위 오류 방지)
        int f = Mathf.Clamp(player.Frame, 0, rows.Count - 1);
        Row r = rows[f];

        // 1) 지금 프레임의 예측
        GUI.Label(new Rect(x0, y, W, 22), "프레임 예측 (그 프레임을 포함한 창들의 평균)", small); y += 22;
        Color oldC = GUI.contentColor;
        GUI.contentColor = r.pred >= 0 ? Colors[r.pred] : NoPred;
        GUI.Label(new Rect(x0, y, W, 44), r.pred >= 0 ? Names[r.pred].ToUpper() + "  " + (r.conf * 100f).ToString("0") + "%" : "- (준비 구간: 예측 없음)", big);
        GUI.contentColor = oldC; y += 48;

        // 2) 네 동작의 확률 막대
        for (int k = 0; k < 4; k++)
        {
            GUI.Label(new Rect(x0, y, 80, 20), Names[k], small);
            Fill(new Rect(x0 + 84, y + 4, 220, 12), new Color(1f, 1f, 1f, 0.12f));
            if (r.pred >= 0) Fill(new Rect(x0 + 84, y + 4, 220 * Mathf.Clamp01(r.p[k]), 12), Colors[k]);
            GUI.Label(new Rect(x0 + 310, y, 50, 20), r.pred >= 0 ? (r.p[k] * 100f).ToString("0") + "%" : "", small);
            y += 22;
        }
        y += 8;

        // 3) 영상 전체의 답과 정답
        bool ok = videoPred == truth;
        GUI.Label(new Rect(x0, y, W, 24), "영상 전체 예측: " + videoPred.ToUpper(), mid); y += 24;
        if (showTruth)
        {
            GUI.contentColor = ok ? new Color(0.5f, 1f, 0.5f) : new Color(1f, 0.45f, 0.4f);
            GUI.Label(new Rect(x0, y, W, 24), "정답: " + truth.ToUpper() + (ok ? "  (맞음)" : "  (틀림)"), mid);
            GUI.contentColor = oldC;
        }
        y += 30;

        // 4) 시간 띠: 프레임마다의 예측을 색으로. 흰 선이 지금 위치
        if (timeline != null)
        {
            Rect tl = new Rect(x0, y, W, 16);
            GUI.DrawTexture(tl, timeline, ScaleMode.StretchToFill);
            Fill(new Rect(x0 + W * f / Mathf.Max(1, rows.Count - 1) - 1, y - 3, 2, 22), Color.white);
            y += 22;
        }
        GUI.Label(new Rect(x0, y, W, 20), "프레임 " + f + " / " + (rows.Count - 1) + "   " + r.time.ToString("0.00") + "초", small);
        GUI.matrix = oldM;
    }
}
