using System;
using System.Collections;
using System.Collections.Generic;
//using System.Diagnostics;
using System.IO;
using System.Text;
using Unity.VisualScripting;
using UnityEditor;
using UnityEditor.Experimental.GraphView;
using UnityEditorInternal;
using UnityEngine;
using UnityEngine.TextCore.Text;
//using System.Diagnostics;

public class BlazeDataExtraction : RealTimeAnimation
{
    public bool b_play = false;
    public int StartFrame = 1;
    public bool matchVideoFps = false;   // [MODIFIED] 영상 fps에 맞춰 재생 (원본은 1초에 30프레임씩만 넘김)
    public float videoFps = 59.4f;       // [MODIFIED] 골프 영상 fps
    private float playhead = 0f;         // [MODIFIED] 재생 위치(프레임, 소수)
    // [MODIFIED] 골프 영상에서 본 문제에 대한 화면용 보정 (끄면 이전 동작 그대로)
    public bool headNoRoll = true;       // 머리: 귀 두 점의 기울기를 쓰지 않음 (귀 선이 중앙값 29도, 최대 60도 기울어 머리가 옆으로 꺾임)
    public float headSmoothing = 0.35f;  // 머리 회전을 프레임 사이에 부드럽게 (1 = 안 함). 한 프레임에 20도 넘게 튀는 경우가 있었음
    public bool footCalibration = true;  // 발: 영상 첫 구간(어드레스)의 발 방향을 '바닥에 평평한 발'로 맞춤
    public int footCalibFrames = 15;
    private Quaternion headRotPrev = Quaternion.identity;
    private bool headRotInit = false;
    private Dictionary<int, Quaternion> footCorr = new Dictionary<int, Quaternion>();
    private Quaternion footYawRef = Quaternion.identity;   // 어드레스 때 골반의 '좌우 방향만' 담은 회전 (앞으로 숙인 기울기는 뺌)
    // 머리: 얼굴 점(코·귀·눈)의 3D 좌표는 스윙 중에 믿을 수 없었다(같은 프레임에서 세 가지 계산법이 60도 넘게 다름).
    //   골프에서 임팩트 전까지 시선은 공에 있으므로, 임팩트 전에는 머리가 공을 보게 하고 임팩트 뒤에는 가슴 방향을 따라가게 한다.
    //   공 위치는 좌표에 없어서 어드레스 자세에서 추정한다(CalibrateClip 참고).
    public bool headLookAtBall = true;
    public int headReleaseFrames = 12;   // 임팩트 뒤 몇 프레임에 걸쳐 공에서 시선을 떼는지
    private bool clipCalibrated = false;
    private bool ballValid = false;
    private Vector3 ballPos = Vector3.zero;
    private int impactFrame = 0;
    // [MODIFIED 12/19] 골프 자세 맞추기. 캐릭터는 뼈 길이가 사람과 달라 관절 방향만 따라 하면 손과 발의 위치가 어긋난다.
    public bool headFromCsv = true;      // 머리: CSV의 얼굴 점(귀·코) 방향을 그대로 씀. 골프 규칙(공 → 목표)은 Python 후처리(golf_rules.py)가 얼굴 점에 넣어 둠
    public bool chestTwist = true;       // 가슴: 어깨선이 골반선에서 돌아간 만큼 척추를 비틂 (원본은 상체가 골반과 한 덩어리라 백스윙에서 어깨 위치가 틀림)
    public bool pinLeadFoot = true;      // 발: 앞발을 처음 자리에 고정(몸 전체를 옮김), 뒷발은 좌표의 발목 위치에 맞춤(IK)
    public bool leadIsRight = false;     // 왼손잡이면 켬 (앞발 = 오른발)
    public bool footOnRestHeight = true; // 발 높이를 캐릭터 기본 자세의 발 높이에 맞춤 (바닥에 붙임)
    public bool joinHandsIK = true;      // 손: 두 손을 한 점(그립)에 모음 (IK)
    public bool interpolateFrames = true;// 프레임 사이 보간 (영상 fps로 재생할 때)
    public float handGap = 0.10f;        // 두 손목 사이 거리 (m, 사람 기준)
    private List<Transform> spineBones = new List<Transform>();
    private List<Quaternion> spineRestLocal = new List<Quaternion>();
    private float twistPrev = 0f;
    private bool anchorsSet = false;
    private Vector3 leadAnchor, trailAnchor, trailData0;
    private Dictionary<int, float> footRestY = new Dictionary<int, float>();
    public void ResetDisplayState() { headRotInit = false; footCorr.Clear(); clipCalibrated = false; ballValid = false; anchorsSet = false; twistPrev = 0f; }
    public BlazePoseDataFile _BlazeMotionData;
    public Actor Character;

    // joint root cubes
    public Transform jointRoot;
    public float cube_scale = 0.02f;
    public float human_size_scale = 5f;
    public float bone_size = 0.12f;

    public GameObject capsulePrefab;     // 기본 캡슐 프리팹
    [SerializeField] 
    public List<GameObject> capsules = new List<GameObject>();
    public float capsuleRadius = 0.15f;


    private List<GameObject> jointCubes = new List<GameObject>();
    public BlazePoseSkeletonBuilder skel_build_bp;

    // 회전 리타게팅용 캐시
    private Dictionary<int, Quaternion> boneRestRotations = new Dictionary<int, Quaternion>();
    private Dictionary<int, Vector3> boneRestDir = new Dictionary<int, Vector3>(); // 본이 바라보는 기본 방향
    private bool restPoseCaptured = false;

    // Blaze index별로 "어느 자식을 보고 방향을 잡을지" 정의
    // (부모 Blaze → 자식 Blaze)
    private static readonly Dictionary<int, int> directionChildMap = new Dictionary<int, int>
    {
        {11, 13}, // LeftUpperArm  -> LeftElbow
        {13, 15}, // LeftLowerArm  -> LeftWrist
        {12, 14}, // RightUpperArm -> RightElbow
        {14, 16}, // RightLowerArm -> RightWrist
        {23, 25}, // LeftUpperLeg  -> LeftKnee
        {25, 27}, // LeftLowerLeg  -> LeftAnkle
        {24, 26}, // RightUpperLeg -> RightKnee
        {26, 28}, // RightLowerLeg -> RightAnkle
        {27, 31}, // LeftFoot -> LeftToes
        {28, 32}, // RightFoot -> RightToes
    };

    protected override void Setup()
    {
        _BlazeMotionData = ScriptableObject.CreateInstance<BlazePoseDataFile>();
        b_play = false;
        cube_scale = 0.02f;
    }
    protected override void Close()
    {

    }
    
    //feed functions
    Vector3 ConvertBlazeToUnity(Vector3 bp)
    {
        // y축 반전, z축 방향 전환 (필요 시)
        return new Vector3(-bp.x, bp.y, -bp.z);
    }
    public void UpdateCubes(Transform jointRoot, Vector3[] currentPose)
    {
        if (jointRoot == null)
        {
            Debug.LogWarning(" joint_root is null. Please assign it first.");
            return;
        }

        if (currentPose == null || currentPose.Length == 0)
        {
            Debug.LogWarning("currentPose is empty.");
            return;
        }

        // joint_root 아래의 자식들 중 joint_i 이름을 가진 오브젝트를 찾아 업데이트
        for (int i = 0; i < currentPose.Length; i++)
        {
            Transform joint = jointRoot.Find($"joint_{i}");
            if (joint != null)
            {
                Vector3 position_blaze_to_unity = ConvertBlazeToUnity(currentPose[i])*human_size_scale;
                joint.localPosition = position_blaze_to_unity;
                joint.transform.localScale = new Vector3(capsuleRadius, capsuleRadius, capsuleRadius);
            
            }
            else
            {
                Debug.LogWarning($"⚠️ joint_{i} not found under {jointRoot.name}");
            }
        }
    }
    public Quaternion ComputeRotation(Vector3[] worldJointPos)
    {
        // 1. compute forward
        Vector3 leftShoulder = worldJointPos[11];
        Vector3 rightShoulder = worldJointPos[12];
        Vector3 leftHip = worldJointPos[23];
        Vector3 rightHip = worldJointPos[24];
        // 1.1. right vector
        // [MODIFIED] 어깨선 대신 골반선으로 몸 방향을 정함.
        //   골프 백스윙에서 어깨는 약 85도 도는데 골반은 덜 돈다. 어깨선을 쓰면 골반·다리·머리까지 통째로 돌아 부자연스러움.
        // Vector3 right_axis = rightShoulder - leftShoulder;   // 원본
        Vector3 right_axis = rightHip - leftHip;
        right_axis[1] = 0; // horizontal projection of shoulder vector
        right_axis = right_axis.normalized;
        // 1.2. up vector
        Vector3 shoulder_center = (leftShoulder + rightShoulder)/2;
        Vector3 hip_center      = (leftHip + rightHip)/2;
        Vector3 up = (shoulder_center - hip_center).normalized;
        // 1.3. compute forward & orthogonalized up axis
        Vector3 forward_axis = Vector3.Cross(right_axis,up).normalized;
        Vector3 up_axis = Vector3.Cross(forward_axis,right_axis).normalized;

        // 2. compute rotation
        Matrix4x4 rotMatrix = Matrix4x4.identity;
        rotMatrix.SetColumn(0, new Vector4(right_axis.x, right_axis.y, right_axis.z, 0f));     // X axis
        rotMatrix.SetColumn(1, new Vector4(up_axis.x,    up_axis.y,    up_axis.z,    0f));     // Y axis
        rotMatrix.SetColumn(2, new Vector4(forward_axis.x, forward_axis.y, forward_axis.z, 0f)); // Z axis
        rotMatrix.SetColumn(3, new Vector4(0,0,0,1));
        
        return rotMatrix.rotation;
    }
    // [MODIFIED] 얼굴 점(두 귀, 코)으로 머리 방향 계산. 원본은 머리에 방향을 정해 줄 짝 관절이 없어 몸 방향을 그대로 따라감
    public Quaternion ComputeHeadRotation(Vector3[] worldJointPos)
    {
        Vector3 leftEar = worldJointPos[7];
        Vector3 rightEar = worldJointPos[8];
        Vector3 ear_center = (leftEar + rightEar) / 2;
        Vector3 shoulder_center = (worldJointPos[11] + worldJointPos[12]) / 2;

        Vector3 up = (ear_center - shoulder_center).normalized;
        // [MODIFIED] 귀 두 점은 14cm밖에 안 떨어져 있어 깊이 오차가 조금만 있어도 귀 선이 크게 기운다.
        //   그래서 귀 선을 쓰지 않고, 앞 방향은 코가 있는 쪽, 좌우 기울기는 목 방향으로 정한다 (고개 끄덕임·돌림은 유지, 옆으로 꺾임만 제거)
        if (headNoRoll)
        {
            Vector3 f = worldJointPos[0] - ear_center;
            if (f.sqrMagnitude > 1e-8f)
            {
                f.Normalize();
                Vector3 r = Vector3.Cross(up, f);
                if (r.sqrMagnitude > 1e-6f)
                {
                    r.Normalize();
                    Vector3 u = Vector3.Cross(f, r).normalized;
                    Matrix4x4 m = Matrix4x4.identity;
                    m.SetColumn(0, new Vector4(r.x, r.y, r.z, 0f));
                    m.SetColumn(1, new Vector4(u.x, u.y, u.z, 0f));
                    m.SetColumn(2, new Vector4(f.x, f.y, f.z, 0f));
                    m.SetColumn(3, new Vector4(0, 0, 0, 1));
                    return m.rotation;
                }
            }
        }
        Vector3 right_axis = (rightEar - leftEar).normalized;
        Vector3 forward_axis = Vector3.Cross(right_axis, up).normalized;
        // 귀 두 점만으로는 앞뒤가 뒤집힐 수 있어 코가 있는 쪽을 앞으로 맞춤
        if (Vector3.Dot(forward_axis, worldJointPos[0] - ear_center) < 0) forward_axis = -forward_axis;
        Vector3 up_axis = Vector3.Cross(forward_axis, right_axis).normalized;
        right_axis = Vector3.Cross(up_axis, forward_axis).normalized;

        Matrix4x4 rotMatrix = Matrix4x4.identity;
        rotMatrix.SetColumn(0, new Vector4(right_axis.x, right_axis.y, right_axis.z, 0f));
        rotMatrix.SetColumn(1, new Vector4(up_axis.x, up_axis.y, up_axis.z, 0f));
        rotMatrix.SetColumn(2, new Vector4(forward_axis.x, forward_axis.y, forward_axis.z, 0f));
        rotMatrix.SetColumn(3, new Vector4(0, 0, 0, 1));
        return rotMatrix.rotation;
    }

    Vector3 ToPelvisLocal(Vector3 worldJoint, Quaternion pelvisRot, Vector3 pelvisPos)
    {
        // 1) translation 제거
        Vector3 p = worldJoint - pelvisPos;

        // 2) rotation 역변환 적용
        //   world → local 이므로 inverse 회전 적용
        return Quaternion.Inverse(pelvisRot) * p;
    }

    public void ComputeLocalPositions(Vector3[] worldJointPos, out Matrix4x4 origin, out Vector3[] localJointPos)
    {
        int hipL = 23;
        int hipR = 24;
        // pelvis position
        Vector3 hipPos = (worldJointPos[hipL] + worldJointPos[hipR]) * 0.5f;
        // pelvis rotation
        Quaternion hipRot = ComputeRotation(worldJointPos);
        // pelvis world origin
        Matrix4x4 pelvis = Matrix4x4.identity; 
        pelvis.SetTRS(hipPos,hipRot,pelvis.GetScale());
        origin = pelvis;
        // compute local positions
        Vector3[] _localJntPos = new Vector3[worldJointPos.Length];
        for (int i=0; i <worldJointPos.Length; i++)
        {
            _localJntPos[i] = ToPelvisLocal(worldJointPos[i],hipRot,hipPos);
        }
        localJointPos = _localJntPos;

    }
    public void UpdateBlazePose(BlazePoseSkeletonBuilder skel_bp, Vector3[] currentPose)
    {
        if (currentPose == null || currentPose.Length == 0) return;
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0) return;
        if (Character == null || Character.Bones == null) return;

        // 첫 프레임에 아직 캡처 안 했으면 T-pose 기준 정보 저장
        if (!restPoseCaptured)
        {
            CaptureRestPose(skel_bp);
        }

        // 1) BlazePose 좌표를 Unity 좌표로 모두 변환
        Vector3[] worldJointPos = new Vector3[currentPose.Length];
        for (int i = 0; i < currentPose.Length; i++)
        {
            worldJointPos[i] = ConvertBlazeToUnity(currentPose[i]) * human_size_scale;
        }

        // 2) compute pelvis origin
        Matrix4x4 pelvis = Matrix4x4.identity;
        Vector3[] local_positions = new Vector3[currentPose.Length];
        ComputeLocalPositions(worldJointPos,out pelvis,out local_positions);
        Character.Bones[2].Transform.SetPositionAndRotation(pelvis.GetPosition(),pelvis.rotation);

        // [MODIFIED 12/19] 2.5) 가슴 비틀림: 어깨선이 골반선에서 척추 둘레로 돌아간 각도만큼 척추 뼈들을 나눠 돌린다
        if (spineBones.Count > 0)
        {
            for (int i = 0; i < spineBones.Count; i++) spineBones[i].localRotation = spineRestLocal[i];
            if (chestTwist)
            {
                Vector3 hipC = (worldJointPos[23] + worldJointPos[24]) * 0.5f;
                Vector3 shC = (worldJointPos[11] + worldJointPos[12]) * 0.5f;
                Vector3 axis = (shC - hipC).normalized;
                Vector3 hLine = Vector3.ProjectOnPlane(worldJointPos[24] - worldJointPos[23], axis);
                Vector3 sLine = Vector3.ProjectOnPlane(worldJointPos[12] - worldJointPos[11], axis);
                if (hLine.sqrMagnitude > 1e-8f && sLine.sqrMagnitude > 1e-8f)
                {
                    float twist = Mathf.Clamp(Vector3.SignedAngle(hLine, sLine, axis), -110f, 110f);
                    twist = Mathf.Lerp(twistPrev, twist, 0.6f);   // 한 프레임 튐 완화
                    twistPrev = twist;
                    Quaternion step = Quaternion.AngleAxis(twist / spineBones.Count, axis);
                    for (int i = 0; i < spineBones.Count; i++) spineBones[i].rotation = step * spineBones[i].rotation;
                }
            }
        }

        // 3) 각 본의 회전을 방향 벡터 기반으로 갱신
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue;

            if (parentBlaze < 0 || parentBlaze >= worldJointPos.Length) continue;
            if (childBlaze < 0 || childBlaze >= worldJointPos.Length) continue;

            if (!boneRestRotations.ContainsKey(parentBone) ||
                !boneRestDir.ContainsKey(parentBone))
                continue;

            // BlazePose 기준 현재 방향 (부모 -> 자식)
            Vector3 targetDir = worldJointPos[childBlaze] - worldJointPos[parentBlaze];
            if (targetDir.sqrMagnitude < 1e-6f) continue;
            targetDir.Normalize();

            // 캐릭터 기본 포즈에서의 방향 / 회전
            Vector3 restDir = boneRestDir[parentBone];

            // [MODIFIED] 발: BlazePose의 발목→발끝 방향과 캐릭터의 발목→발가락 뼈 방향은 기준점이 달라(발끝 vs 발볼)
            //   그대로 맞추면 발 앞쪽이 들려 보인다. 영상 첫 구간(어드레스, 발이 바닥에 평평)의 방향을 기준으로 삼아 그 차이만큼 보정한다.
            //   이후의 변화(피니시에서 뒤꿈치가 들리는 것 등)는 그대로 남는다.
            if (footCalibration && (parentBlaze == 27 || parentBlaze == 28))
            {
                if (!clipCalibrated) CalibrateClip();
                if (!footCorr.ContainsKey(parentBlaze))
                    footCorr[parentBlaze] = ComputeFootCorrection(parentBlaze, childBlaze, restDir);
                targetDir = (footCorr[parentBlaze] * targetDir).normalized;
                // 발은 골반 회전(앞으로 숙임 포함)이 아니라 어드레스의 좌우 방향만을 기준으로 돌린다.
                // 골반 회전을 기준으로 쓰면 상체를 숙인 만큼 발끝이 바닥 아래로 내려간다.
                Quaternion footDelta = Quaternion.FromToRotation(footYawRef * restDir, targetDir);
                Character.Bones[parentBone].Transform.rotation = footDelta * footYawRef * boneRestRotations[parentBone];
                continue;
            }
            Quaternion restRot = boneRestRotations[parentBone];

            // 기본 방향 -> 현재 방향으로 회전 델타 계산
            Quaternion delta = Quaternion.FromToRotation(pelvis.rotation * restDir, targetDir);
            
            // 최종 회전 = 델타 * 기본 회전
            Character.Bones[parentBone].Transform.rotation = delta * pelvis.rotation * restRot;
        }

        // [MODIFIED 12/19] 3.5) 앞발 고정 + 뒷발 IK
        int leadB = leadIsRight ? 28 : 27, trailB = leadIsRight ? 27 : 28;
        int trailUp = leadIsRight ? 23 : 24, trailLow = leadIsRight ? 25 : 26;
        if (pinLeadFoot && skel_bp.boneMap.ContainsKey(leadB) && skel_bp.boneMap.ContainsKey(trailB)
            && skel_bp.boneMap.ContainsKey(trailUp) && skel_bp.boneMap.ContainsKey(trailLow))
        {
            Transform leadT = Character.Bones[skel_bp.boneMap[leadB]].Transform;
            Transform trailT = Character.Bones[skel_bp.boneMap[trailB]].Transform;
            Quaternion leadRot = leadT.rotation, trailRot = trailT.rotation;
            if (!anchorsSet)
            {
                leadAnchor = leadT.position; trailAnchor = trailT.position;
                if (footOnRestHeight)
                {
                    float y;
                    if (footRestY.TryGetValue(skel_bp.boneMap[leadB], out y)) leadAnchor.y = y;
                    if (footRestY.TryGetValue(skel_bp.boneMap[trailB], out y)) trailAnchor.y = y;
                }
                trailData0 = worldJointPos[trailB] - worldJointPos[leadB];
                anchorsSet = true;
            }
            Character.Bones[2].Transform.position += leadAnchor - leadT.position;
            Vector3 trailTarget = trailAnchor + ((worldJointPos[trailB] - worldJointPos[leadB]) - trailData0);
            if (!clipCalibrated) CalibrateClip();
            // 무릎은 지금 골반이 향한 쪽으로만 굽는다. (어드레스 방향으로 고정하면 피니시에서 골반이 목표 쪽으로 돈 뒤 두 다리가 X자로 꼬였다)
            Vector3 kneeHint = Character.Bones[2].Transform.rotation * Vector3.forward;
            kneeHint.y = 0f;
            if (kneeHint.sqrMagnitude < 1e-6f) kneeHint = footYawRef * Vector3.forward;
            TwoBoneIK(Character.Bones[skel_bp.boneMap[trailUp]].Transform, Character.Bones[skel_bp.boneMap[trailLow]].Transform, trailT, trailTarget, kneeHint);
            // 앞다리도 같은 규칙으로 무릎 방향을 고정 (발 위치는 그대로)
            int leadUp = leadIsRight ? 24 : 23, leadLow = leadIsRight ? 26 : 25;
            if (skel_bp.boneMap.ContainsKey(leadUp) && skel_bp.boneMap.ContainsKey(leadLow))
                TwoBoneIK(Character.Bones[skel_bp.boneMap[leadUp]].Transform, Character.Bones[skel_bp.boneMap[leadLow]].Transform, leadT, leadAnchor, kneeHint);
            leadT.rotation = leadRot; trailT.rotation = trailRot;   // 발의 방향은 위에서 정한 그대로
        }

        // [MODIFIED 12/19] 3.6) 두 손을 그립 한 점에 모음. 앞팔(왼팔) 쪽에 더 가깝게 잡는다
        if (joinHandsIK && skel_bp.boneMap.ContainsKey(11) && skel_bp.boneMap.ContainsKey(13) && skel_bp.boneMap.ContainsKey(15)
            && skel_bp.boneMap.ContainsKey(12) && skel_bp.boneMap.ContainsKey(14) && skel_bp.boneMap.ContainsKey(16))
        {
            int leadW = leadIsRight ? 16 : 15, trailW = leadIsRight ? 15 : 16;
            Transform leadH = Character.Bones[skel_bp.boneMap[leadW]].Transform;
            Transform trailH = Character.Bones[skel_bp.boneMap[trailW]].Transform;
            // 앞팔은 좌표(후처리에서 곧게 편 팔) 그대로 두고, 뒷손만 앞손 옆으로 가져온다. 뒷팔꿈치는 아래쪽으로 접힌다
            Vector3 dir = worldJointPos[trailW] - worldJointPos[leadW];
            dir = dir.sqrMagnitude > 1e-8f ? dir.normalized : (trailH.position - leadH.position).normalized;
            float g = handGap * human_size_scale;
            if (!clipCalibrated) CalibrateClip();
            Vector3 elbowHint = Vector3.down - 0.3f * (footYawRef * Vector3.forward);
            TwoBoneIK(Character.Bones[skel_bp.boneMap[trailW - 4]].Transform, Character.Bones[skel_bp.boneMap[trailW - 2]].Transform, trailH, leadH.position + dir * g, elbowHint);
        }

        // [MODIFIED] 4) 머리: 얼굴 점으로 구한 방향 적용 (몸통과 따로 움직이게)
        if (skel_bp.boneMap.ContainsKey(0) && worldJointPos.Length > 12)
        {
            int headBone = skel_bp.boneMap[0];
            if (boneRestRotations.ContainsKey(headBone))
            {
                if (!clipCalibrated) CalibrateClip();
                Quaternion headRot = headFromCsv ? ComputeHeadFromFacePoints(worldJointPos)
                                   : (headLookAtBall && ballValid) ? ComputeHeadLookAtBall(worldJointPos)
                                                                   : ComputeHeadRotation(worldJointPos);
                // [MODIFIED] 머리 회전이 프레임마다 튀지 않게 이전 프레임과 섞음
                if (headSmoothing < 1f)
                {
                    headRotPrev = headRotInit ? Quaternion.Slerp(headRotPrev, headRot, Mathf.Clamp01(headSmoothing)) : headRot;
                    headRotInit = true;
                    headRot = headRotPrev;
                }
                Character.Bones[headBone].Transform.rotation = headRot * boneRestRotations[headBone];
            }
        }
    }


    // [MODIFIED 12/19] 얼굴 점을 그대로 믿고 머리 방향을 정함: 오른쪽 = 귀 선, 앞 = 코 쪽
    Quaternion ComputeHeadFromFacePoints(Vector3[] w)
    {
        Vector3 r = w[8] - w[7];
        Vector3 f = w[0] - (w[7] + w[8]) * 0.5f;
        if (r.sqrMagnitude < 1e-8f || f.sqrMagnitude < 1e-8f) return ComputeHeadRotation(w);
        r.Normalize();
        f = f - r * Vector3.Dot(f, r);
        if (f.sqrMagnitude < 1e-8f) return ComputeHeadRotation(w);
        f.Normalize();
        Vector3 u = Vector3.Cross(f, r).normalized;
        Matrix4x4 m = Matrix4x4.identity;
        m.SetColumn(0, new Vector4(r.x, r.y, r.z, 0f));
        m.SetColumn(1, new Vector4(u.x, u.y, u.z, 0f));
        m.SetColumn(2, new Vector4(f.x, f.y, f.z, 0f));
        m.SetColumn(3, new Vector4(0, 0, 0, 1));
        return m.rotation;
    }

    // [MODIFIED 12/19] 두 마디 IK: a(어깨/엉덩이) - b(팔꿈치/무릎) - c(손/발)에서 c가 target에 오도록 a, b를 돌린다. 굽는 방향은 지금 방향을 유지
    //   hint를 주면 굽는 방향을 그쪽으로 고정한다 (무릎은 앞, 뒷팔꿈치는 아래). 거의 펴진 관절은 지금 방향이 프레임마다 뒤집혀 튀었다
    void TwoBoneIK(Transform a, Transform b, Transform c, Vector3 target, Vector3? hint = null)
    {
        Vector3 pa = a.position, pb = b.position, pc = c.position;
        float lab = (pb - pa).magnitude, lbc = (pc - pb).magnitude;
        if (lab < 1e-5f || lbc < 1e-5f) return;
        Vector3 at = target - pa;
        if (at.sqrMagnitude < 1e-10f) return;
        float lat = Mathf.Clamp(at.magnitude, Mathf.Abs(lab - lbc) + 1e-3f, lab + lbc - 1e-3f);
        Vector3 dir = at.normalized;
        Vector3 pole = hint.HasValue ? hint.Value - dir * Vector3.Dot(hint.Value, dir)
                                     : (pb - pa) - dir * Vector3.Dot(pb - pa, dir);
        if (pole.sqrMagnitude < 1e-8f) pole = (pb - pa) - dir * Vector3.Dot(pb - pa, dir);
        if (pole.sqrMagnitude < 1e-8f) pole = Vector3.Cross(dir, Vector3.up);
        if (pole.sqrMagnitude < 1e-8f) pole = Vector3.Cross(dir, Vector3.right);
        pole.Normalize();
        float x = (lab * lab - lbc * lbc + lat * lat) / (2f * lat);
        float h = Mathf.Sqrt(Mathf.Max(0f, lab * lab - x * x));
        Vector3 newB = pa + dir * x + pole * h;
        a.rotation = Quaternion.FromToRotation(pb - pa, newB - pa) * a.rotation;
        b.rotation = Quaternion.FromToRotation(c.position - b.position, (pa + dir * lat) - b.position) * b.rotation;
    }

    // [MODIFIED] 영상 첫 구간의 평균 발 방향을 '기본 포즈의 발 방향(바닥에 평평)'으로 돌려 주는 보정 회전
    Quaternion ComputeFootCorrection(int parentBlaze, int childBlaze, Vector3 restDir)
    {
        if (_BlazeMotionData == null || _BlazeMotionData.frameDict == null) return Quaternion.identity;
        Vector3 sum = Vector3.zero;
        Vector3 restSum = Vector3.zero;
        int used = 0;
        for (int f = 0; f < footCalibFrames; f++)
        {
            List<Vector3> fr;
            if (!_BlazeMotionData.frameDict.TryGetValue(f, out fr) || fr == null || fr.Count < 33) continue;
            Vector3[] w = new Vector3[fr.Count];
            for (int i = 0; i < fr.Count; i++) w[i] = ConvertBlazeToUnity(fr[i]) * human_size_scale;
            Vector3 d = w[childBlaze] - w[parentBlaze];
            if (d.sqrMagnitude < 1e-6f) continue;
            sum += d.normalized;
            used++;
        }
        if (used == 0 || sum.sqrMagnitude < 1e-6f) return Quaternion.identity;
        return Quaternion.FromToRotation(sum.normalized, (footYawRef * restDir).normalized);
    }

    // [MODIFIED] 영상 하나를 재생하기 시작할 때 한 번: 어드레스의 몸 방향, 공 위치 추정, 임팩트 프레임
    void CalibrateClip()
    {
        clipCalibrated = true;
        ballValid = false;
        footYawRef = Quaternion.identity;
        if (_BlazeMotionData == null || _BlazeMotionData.frameDict == null) return;
        var fd = _BlazeMotionData.frameDict;

        Vector3 hipRight = Vector3.zero, shoulderC = Vector3.zero, handsC = Vector3.zero, feetC = Vector3.zero;
        float floorY = 0f; int used = 0;
        for (int f = 0; f < footCalibFrames; f++)
        {
            List<Vector3> fr;
            if (!fd.TryGetValue(f, out fr) || fr == null || fr.Count < 33) continue;
            Vector3[] w = new Vector3[33];
            for (int i = 0; i < 33; i++) w[i] = ConvertBlazeToUnity(fr[i]) * human_size_scale;
            Vector3 hr = w[24] - w[23]; hr.y = 0f;
            hipRight += hr;
            shoulderC += (w[11] + w[12]) * 0.5f;
            handsC += (w[15] + w[16]) * 0.5f;
            feetC += (w[29] + w[30] + w[31] + w[32]) * 0.25f;
            floorY += Mathf.Min(Mathf.Min(w[29].y, w[30].y), Mathf.Min(w[31].y, w[32].y));
            used++;
        }
        if (used == 0) return;
        hipRight /= used; shoulderC /= used; handsC /= used; feetC /= used; floorY /= used;

        if (hipRight.sqrMagnitude > 1e-8f)
        {
            Vector3 fwd = Vector3.Cross(hipRight.normalized, Vector3.up);   // ComputeRotation과 같은 방향 규칙
            footYawRef = Quaternion.LookRotation(fwd, Vector3.up);
        }

        // 공 위치(추정): 좌표에 공이 없으므로 어드레스 자세에서 정한다.
        //   바닥 위, 발 중심에서 몸 앞쪽으로 '손이 발보다 앞에 나온 거리의 2배'만큼 (0.25~1.0 m로 제한), 좌우 위치는 손과 같게.
        //   (어깨→손 선을 바닥까지 늘이는 방법은 공이 발 앞 0.1~0.45 m로 너무 가깝게 나와 쓰지 않음)
        if (hipRight.sqrMagnitude > 1e-8f)
        {
            Vector3 rgt = hipRight.normalized;
            Vector3 fwd = Vector3.Cross(rgt, Vector3.up);
            Vector3 d = handsC - feetC;
            float ahead = Mathf.Clamp(2f * Vector3.Dot(d, fwd), 0.25f * human_size_scale, 1.0f * human_size_scale);
            Vector3 b = feetC + fwd * ahead + rgt * Vector3.Dot(d, rgt);
            b.y = floorY;
            ballPos = b;
            ballValid = true;
        }

        // 임팩트: 두 손목이 가장 빠른 프레임
        float best = -1f; impactFrame = 0;
        for (int f = 11; f < fd.Count; f++)
        {
            List<Vector3> a, c;
            if (!fd.TryGetValue(f - 1, out a) || !fd.TryGetValue(f + 1, out c) || a.Count < 33 || c.Count < 33) continue;
            float v = (c[15] - a[15]).magnitude + (c[16] - a[16]).magnitude;
            if (v > best) { best = v; impactFrame = f; }
        }
    }

    // [MODIFIED] 임팩트 전: 공을 봄. 임팩트 뒤: 가슴 방향을 따라감
    Quaternion ComputeHeadLookAtBall(Vector3[] w)
    {
        Vector3 earC = (w[7] + w[8]) * 0.5f;
        Vector3 shoulderC = (w[11] + w[12]) * 0.5f;
        Vector3 neckUp = (earC - shoulderC).normalized;

        Quaternion qBall = AxesToRotation(ballPos - earC, neckUp);

        Vector3 chestRight = w[12] - w[11];
        Vector3 chestUp = (shoulderC - (w[23] + w[24]) * 0.5f).normalized;
        Vector3 chestFwd = Vector3.Cross(chestRight.normalized, chestUp);
        Quaternion qBody = AxesToRotation(chestFwd, Vector3.up);

        float wgt = Mathf.Clamp01((Frame - impactFrame - 2) / (float)Mathf.Max(1, headReleaseFrames));
        return Quaternion.Slerp(qBall, qBody, wgt);
    }

    Quaternion AxesToRotation(Vector3 forward, Vector3 upHint)
    {
        if (forward.sqrMagnitude < 1e-8f) return Quaternion.identity;
        Vector3 f = forward.normalized;
        Vector3 r = Vector3.Cross(upHint, f);
        if (r.sqrMagnitude < 1e-6f) r = Vector3.Cross(Vector3.up, f);
        if (r.sqrMagnitude < 1e-6f) r = Vector3.right;
        r.Normalize();
        Vector3 u = Vector3.Cross(f, r).normalized;
        Matrix4x4 m = Matrix4x4.identity;
        m.SetColumn(0, new Vector4(r.x, r.y, r.z, 0f));
        m.SetColumn(1, new Vector4(u.x, u.y, u.z, 0f));
        m.SetColumn(2, new Vector4(f.x, f.y, f.z, 0f));
        m.SetColumn(3, new Vector4(0, 0, 0, 1));
        return m.rotation;
    }

    public void DrawBlazeSkel(BlazePoseSkeletonBuilder skel_bp, float boneSize, Color boneColor)
    {
        // 1. boneMap이 없거나 비어있으면 바로 리턴
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] boneMap is not initialized — skipping draw.");
            return;
        }

        // 2. blazePoseBones도 체크
        if (skel_bp.blazePoseBones == null || skel_bp.blazePoseBones.GetLength(0) == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] blazePoseBones is not defined — skipping draw.");
            return;
        }

        UltiDraw.Begin();

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= Character.Bones.Length) continue;
            if (child < 0 || child >= Character.Bones.Length) continue;
            if (Character.Bones[map_parent] == null || Character.Bones[map_child] == null) continue;

            Vector3 parentPos = Character.Bones[map_parent].Transform.position;
            Vector3 childPos = Character.Bones[map_child].Transform.position;

            float length = Vector3.Distance(parentPos, childPos);

            //UltiDraw.DrawLine(parentPos, childPos,boneSize, boneColor);

            UltiDraw.DrawBone(
                parentPos,
                Quaternion.FromToRotation(Vector3.forward, (childPos - parentPos).normalized),
                12.5f * boneSize * length,
                length,
                Color.grey
            ); // boneColor.Transparent(1f)
        }

        UltiDraw.End();
    }
    
    // Capsule visualization
    public void BuildCapsules(BlazePoseSkeletonBuilder skel_bp)
    {
        // 이전 캡슐 제거
        foreach (var cap in capsules)
            DestroyImmediate(cap);
        capsules.Clear();

        if (capsulePrefab == null)
        {
            capsulePrefab = GameObject.CreatePrimitive(PrimitiveType.Capsule);
            capsulePrefab.name = "CapsulePrefab";
            capsulePrefab.SetActive(true); // 템플릿용
        }

        GameObject capsuleRoot = new GameObject("Capsules");
        // 캡슐 생성
        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            GameObject capsule = Instantiate(capsulePrefab, capsuleRoot.transform);
            capsule.name = $"Capsule_{i}";
            capsule.transform.localScale = new Vector3(capsuleRadius, 0.05f, capsuleRadius);
            capsules.Add(capsule);
        }
    }

    public void EnsureCapsulesExist(BlazePoseSkeletonBuilder skel_bp)
    {
        if (capsules == null)
            capsules = new List<GameObject>();

        // 리스트 길이, null 요소까지 모두 체크해서 이상하면 재빌드
        bool needRebuild = false;

        int expectedCount = skel_bp.blazePoseBones.GetLength(0);

        if (capsules.Count != expectedCount)
        {
            needRebuild = true;
        }
        else
        {
            for (int i = 0; i < capsules.Count; i++)
            {
                if (capsules[i] == null)
                {
                    needRebuild = true;
                    break;
                }
            }
        }

        if (needRebuild)
        {
            Debug.Log("Capsules are missing or invalid — rebuilding.");
            BuildCapsules(skel_build_bp);
        }
        else
        {
            Debug.Log("Using existing capsules from Inspector.");
        }
    }


    public void UpdateCapsules(BlazePoseSkeletonBuilder skel_bp, Actor actor)
    {
        // 안전장치
        if (skel_bp == null || skel_bp.boneMap == null) return;
        if (capsules == null || capsules.Count == 0) return;

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            // boneMap에 인덱스가 없으면 그냥 스킵
            if (!skel_bp.boneMap.ContainsKey(parent) ||
                !skel_bp.boneMap.ContainsKey(child))
            {
                continue;
            }

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= actor.Bones.Length) continue;
            if (child < 0 || child >= actor.Bones.Length) continue;
            if (actor.Bones[map_parent] == null || actor.Bones[map_child] == null) continue;

            // 캡슐 null 체크 방어코드
            if (i >= capsules.Count || capsules[i] == null) continue;

            Vector3 parentPos = actor.Bones[map_parent].Transform.position;
            Vector3 childPos = actor.Bones[map_child].Transform.position;

            bool isHand = false;
            UpdateCapsuleTransform(capsules[i], parentPos, childPos, isHand);
        }
    }


    // ============================
    // ③ 캡슐 위치/회전 업데이트
    // ============================
    private void UpdateCapsuleTransform(GameObject capsule, Vector3 start, Vector3 end, bool isHand)
    {
        Vector3 offset = end - start;
        Vector3 position = start + offset / 2.0f;
        capsule.transform.position = position;
        capsule.transform.rotation = Quaternion.FromToRotation(Vector3.up, offset);

        float length = offset.magnitude;
        capsule.transform.localScale = new Vector3(capsuleRadius, length / 2.0f + 0.03f, capsuleRadius);

        if (isHand && capsule.transform.childCount > 0)
        {
            Transform hand = capsule.transform.GetChild(0);
            if (hand != null)
            {
                hand.localScale = new Vector3(capsuleRadius, 1.0f, capsuleRadius);
                hand.localRotation = Quaternion.FromToRotation(Vector3.up, offset);
                hand.position = end;
            }
        }
    }

    /// <summary>
    /// 캐릭터 T-pose 상태에서
    /// - 각 본의 기본 회전
    /// - 각 본이 바라보는 기본 방향(부모→자식)
    /// 을 한 번만 저장
    /// </summary>
    public void CaptureRestPose(BlazePoseSkeletonBuilder skel_bp)
    {
        boneRestRotations.Clear();
        boneRestDir.Clear();
        restPoseCaptured = false;

        if (Character == null || Character.Bones == null)
        {
            Debug.LogWarning("[BlazeDataExtraction] Character is null, cannot capture rest pose.");
            return;
        }

        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[BlazeDataExtraction] skel_bp / boneMap not ready.");
            return;
        }

        // 1) 각 본의 월드 기준 기본 회전 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int boneIndex = kv.Value;
            if (boneIndex < 0 || boneIndex >= Character.Bones.Length) continue;

            Transform t = Character.Bones[boneIndex].Transform;
            boneRestRotations[boneIndex] = t.rotation;
        }

        // 2) 각 본이 바라보는 방향 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue; // Blaze joint는 방향을 정의X

            if (!skel_bp.boneMap.ContainsKey(childBlaze))
                continue; // 자식 Blaze가 매핑돼 있지 않으면 스킵

            int childBone = skel_bp.boneMap[childBlaze];

            Transform tParent = Character.Bones[parentBone].Transform;
            Transform tChild = Character.Bones[childBone].Transform;

            Vector3 dir = tChild.position - tParent.position;
            if (dir.sqrMagnitude < 1e-6f) continue;
            dir.Normalize();

            boneRestDir[parentBone] = dir;
        }


        // [MODIFIED 12/19] 척추 뼈(가슴 비틀림용)와 기본 자세의 발 높이
        spineBones.Clear(); spineRestLocal.Clear(); footRestY.Clear();
        Animator animRest = Character.GetComponentInChildren<Animator>();
        if (animRest != null && animRest.isHuman)
        {
            foreach (HumanBodyBones hb in new HumanBodyBones[] { HumanBodyBones.Spine, HumanBodyBones.Chest, HumanBodyBones.UpperChest })
            {
                Transform t = animRest.GetBoneTransform(hb);
                if (t != null) { spineBones.Add(t); spineRestLocal.Add(t.localRotation); }
            }
        }
        foreach (int fb in new int[] { 27, 28 })
            if (skel_bp.boneMap.ContainsKey(fb))
                footRestY[skel_bp.boneMap[fb]] = Character.Bones[skel_bp.boneMap[fb]].Transform.position.y;

        restPoseCaptured = true;
        Debug.Log("[BlazeDataExtraction] Rest pose captured.");
    }


    protected override void Feed()
    {
        // Vector3 vector = _BlazeMotionData.frameDict[0][0];
        // Debug.Log("see " + vector);
        if (b_play)
        {

            // import single data from csvList;
            if (Frame == StartFrame)
            {
                _BlazeMotionData.ImportCSVData(_BlazeMotionData.selectedData, 1.0f);
                playhead = 0f;   // [MODIFIED]
                ResetDisplayState();   // [MODIFIED] 영상이 바뀌면 머리·발 보정 상태 초기화
                EnsureCapsulesExist(skel_build_bp);
            }

            // initialize the data
            if (Frame >= _BlazeMotionData.frameDict.Count)
            {
                b_play = false;
                return;
            }
            else
            {
                Vector3[] currentPose = _BlazeMotionData.frameDict[Frame].ToArray();
                // [MODIFIED 12/19] 영상 fps로 재생할 때 프레임 사이를 이어 줌 (느리게 재생해도 뚝뚝 끊기지 않게)
                if (matchVideoFps && interpolateFrames)
                {
                    List<Vector3> nextPose;
                    float frac = playhead - Mathf.Floor(playhead);
                    if (frac > 0f && _BlazeMotionData.frameDict.TryGetValue(Frame + 1, out nextPose) && nextPose.Count == currentPose.Length)
                        for (int i = 0; i < currentPose.Length; i++) currentPose[i] = Vector3.Lerp(currentPose[i], nextPose[i], frac);
                }

                //Debug.Log($" Frame : {Frame} , currentPose {currentPose[0]} / {currentPose.Length}");
                UpdateBlazePose(skel_build_bp, currentPose);
                
                // [MODIFIED] 영상 fps로 재생: Feed는 1초에 30번 불리므로 한 번에 (영상 fps / 30)프레임씩 넘김
                if (matchVideoFps)
                {
                    playhead += videoFps * Time.fixedDeltaTime;
                    Frame = StartFrame + Mathf.FloorToInt(playhead);
                }
                else
                {
                    Frame++;
                }
            }
        }

    }
    protected override void Read()
    {
    }
    protected override void Postprocess()
    { }
    protected override void OnGUIDerived()
    { }
    protected override void OnRenderObjectDerived()
    {
        //DrawBlazeSkel(skel_build_bp, bone_size, Color.cyan);
    }

    
    [CustomEditor(typeof(BlazeDataExtraction), true)]
    public class BlazeDataExtraction_Editor : Editor
    {
        public BlazeDataExtraction Target;
        public void Awake()
        {
            Target = (BlazeDataExtraction)target;
            //Target.is_random = true;
            Target.skel_build_bp = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        }
        public override void OnInspectorGUI()
        {
            Inspector();
        }
        private void Inspector()
        {
            Utility.ResetGUIColor();
            Utility.SetGUIColor(UltiDraw.LightGrey);

            // Assigning Target Avatar
            EditorGUILayout.BeginVertical();
            Target.Character = (Actor)EditorGUILayout.ObjectField("Source Actor", Target.Character, typeof(Actor), true);
            EditorGUILayout.EndVertical();

            if (Target._BlazeMotionData != null)
            {
                //BlazeData
                Target._BlazeMotionData.MotionCSVFile_Inspector(Target.Character);
            }

            Target.human_size_scale = EditorGUILayout.FloatField("human_scale", Target.human_size_scale);
            // [MODIFIED] 화면용 보정 스위치 (전후 비교용)
            EditorGUILayout.LabelField("골프 자세 맞추기 (12/19)");
            Target.headFromCsv = EditorGUILayout.Toggle("머리: CSV 얼굴 점 그대로", Target.headFromCsv);
            Target.chestTwist = EditorGUILayout.Toggle("가슴: 어깨만큼 비틀기", Target.chestTwist);
            Target.pinLeadFoot = EditorGUILayout.Toggle("발: 앞발 고정 + 뒷발 맞춤", Target.pinLeadFoot);
            Target.footOnRestHeight = EditorGUILayout.Toggle("발 높이를 기본 자세에 맞춤", Target.footOnRestHeight);
            Target.joinHandsIK = EditorGUILayout.Toggle("손: 두 손 모으기", Target.joinHandsIK);
            Target.leadIsRight = EditorGUILayout.Toggle("왼손잡이 (앞발 = 오른발)", Target.leadIsRight);
            EditorGUILayout.LabelField("이전 보정 (위의 머리 옵션이 꺼졌을 때)");
            Target.headLookAtBall = EditorGUILayout.Toggle("머리: 임팩트까지 공 보기", Target.headLookAtBall);
            Target.headNoRoll = EditorGUILayout.Toggle("머리 기울기 보정 (위가 꺼졌을 때)", Target.headNoRoll);
            Target.headSmoothing = EditorGUILayout.Slider("머리 부드럽게 (1=끔)", Target.headSmoothing, 0.05f, 1f);
            Target.footCalibration = EditorGUILayout.Toggle("발 바닥 보정", Target.footCalibration);
            // [MODIFIED] 재생 속도
            Target.matchVideoFps = EditorGUILayout.Toggle("영상 fps로 재생", Target.matchVideoFps);
            Target.videoFps = EditorGUILayout.FloatField("영상 fps (낮추면 느리게)", Target.videoFps);
            Target.interpolateFrames = EditorGUILayout.Toggle("프레임 사이 이어 주기", Target.interpolateFrames);

            EditorGUILayout.Space(10);

            // play button
            if (Utility.GUIButton("reset & play animation", Color.white, Color.red))
            {
                if (Target.Character != null)
                {
                    Animator anim = Target.Character.GetComponentInChildren<Animator>();

                    if (anim != null && anim.isHuman)
                    {
                        // 휴머노이드 캐릭터라면 자동 Humanoid 매핑 사용
                        Target.skel_build_bp.BuildHumanoidMapping(Target.Character, anim);
                    }
                    else
                    {
                        // 아니면 기존 매핑 사용
                        Target.skel_build_bp.BuildMapping(Target.Character);
                    }
                }

                Target.Frame = Target.StartFrame;
                Target.b_play = true;
            }

        }

    }
}
