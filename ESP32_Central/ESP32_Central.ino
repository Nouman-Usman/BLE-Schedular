#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEClient.h>
#include <BLEAddress.h>
#include <Arduino.h>
#include "q_table.h"   // ← YOUR MATLAB Q-TABLE (copy to this folder)

// ── UUIDs — must match Peripheral ──────────────────────────────────────────
#define SERVICE_UUID       "12345678-1234-1234-1234-123456789abc"
#define CHAR_BUDS_UUID     "aaaaaaaa-0000-1000-8000-00805f9b34fb"
#define CHAR_MOUSE_UUID    "bbbbbbbb-0000-1000-8000-00805f9b34fb"
#define CHAR_KBD_UUID      "cccccccc-0000-1000-8000-00805f9b34fb"
#define CHAR_CMD_UUID      "dddddddd-0000-1000-8000-00805f9b34fb"
#define PERIPHERAL_NAME    "BLE_RL_Peripheral"
#define LED_PIN            2

// ── Online-learning hyperparameters (only used in RL mode) ─────────────────
#define RL_ALPHA         0.05f   // Low alpha — trust MATLAB training
#define RL_GAMMA         0.90f
#define RL_EPS_START     0.08f   // Start nearly greedy (MATLAB already trained)
#define RL_EPS_MIN       0.02f
#define RL_EPS_DECAY     0.999f
#define UPDATE_MS        500     // RL decision every 500 ms

// ── Runtime modes ──────────────────────────────────────────────────────────
#define MODE_DEPLOY   0
#define MODE_RL       1
#define MODE_BASELINE 2
int  mode       = MODE_DEPLOY;
bool autoSwitch = true;
#define MODE_DURATION_MS 60000UL  // 60 s per mode in auto cycle

// Baseline fixed intervals (ms)
#define BL_BUDS   20
#define BL_MOUSE  20
#define BL_KBD   100

// ── Runtime Q-table: copied from flash into RAM so we can update it ─────────
float Q[Q_NUM_STATES][Q_NUM_ACTIONS];
float epsilon  = RL_EPS_START;
int   curState  = 0;
int   curAction = 0;

// ── Latency: inter-packet arrival gap (no shared clock needed) ─────────────
#define LAT_N 20
float bLat[LAT_N]={0}, mLat[LAT_N]={0}, kLat[LAT_N]={0};
int   bLI=0, mLI=0, kLI=0;
uint32_t lastBArv=0, lastMArv=0, lastKArv=0;

// ── Packet loss counters ────────────────────────────────────────────────────
uint32_t bSeq=0,bLost=0,bRx=0;
uint32_t mSeq=0,mLost=0,mRx=0;
uint32_t kSeq=0,kLost=0,kRx=0;

// ── Windowed throughput (packets per second) ────────────────────────────────
uint32_t pktWin=0;
float    tpPPS=0.0f;
uint32_t winStart=0;

// ── BLE objects ─────────────────────────────────────────────────────────────
BLEClient*               pClient=nullptr;
BLERemoteService*        pSvc=nullptr;
BLERemoteCharacteristic* pBuds=nullptr, *pMouse=nullptr,
                        *pKbd=nullptr,  *pCmd=nullptr;
bool        connected=false, doConnect=false;
BLEAddress* pAddr=nullptr;
int8_t      rssi=-55;
uint32_t    modeStart=0;
char        csv[256];

// ── Helpers ──────────────────────────────────────────────────────────────────
uint32_t u32(const uint8_t* d, int o){
  return (uint32_t)d[o]|((uint32_t)d[o+1]<<8)|
         ((uint32_t)d[o+2]<<16)|((uint32_t)d[o+3]<<24);
}

float avgLat(float* buf, int n){
  float s=0; int c=0;
  for(int i=0;i<min(n,LAT_N);i++) if(buf[i]>0){s+=buf[i];c++;}
  return c?s/c:0.0f;
}

float lossRate(){
  uint32_t rx=bRx+mRx+kRx, lost=bLost+mLost+kLost;
  return rx+lost>0 ? 100.0f*lost/(rx+lost) : 0.0f;
}

// action_idx = b + m*3 + k*9
void decodeAction(int a, float& b, float& m, float& k){
  b = BUDS_OPTS   [a%3];
  m = MOUSE_OPTS  [(a/3)%3];
  k = KBD_OPTS    [a/9];
}

int greedyAction(int s){
  int best=0;
  for(int a=1;a<Q_NUM_ACTIONS;a++)
    if(Q[s][a]>Q[s][best]) best=a;
  return best;
}

int estimateState(){
  // 2 interference levels × 2 load levels × 3 device counts
  // We always have 3 devices → device_idx=2 → base offset = 4*2 = 8
  int interf = (rssi<=-70) ? 1 : 0;
  int load   = (tpPPS>=100.0f) ? 1 : 0;
  return constrain(interf + 2*load + 8, 0, Q_NUM_STATES-1);
}

float reward(float lat, float tp, float loss){
  return -2.5f*(lat/20.0f) + 2.0f*(tp/200.0f) - 1.2f*(loss/10.0f);
}
void applyIntervals(float b, float m, float k){
  if(!connected||!pCmd) return;
  char cmd[32];
  snprintf(cmd,sizeof(cmd),"CMD:BUDS:%d" ,(int)(b*1000)); pCmd->writeValue(cmd); delay(8);
  snprintf(cmd,sizeof(cmd),"CMD:MOUSE:%d",(int)(m*1000)); pCmd->writeValue(cmd); delay(8);
  snprintf(cmd,sizeof(cmd),"CMD:KBD:%d"  ,(int)(k*1000)); pCmd->writeValue(cmd); delay(8);
}

// ── Notification callbacks — inter-packet gap latency ───────────────────────
static void onBuds(BLERemoteCharacteristic*, uint8_t* d, size_t l, bool){
  if(l<9) return;
  uint32_t seq=u32(d,0), now=millis();
  if(lastBArv&&now>lastBArv){float g=now-lastBArv; if(g<500)bLat[bLI++%LAT_N]=g;}
  lastBArv=now;
  if(bRx&&seq>bSeq+1) bLost+=seq-bSeq-1;
  bSeq=seq; bRx++; pktWin++;
}
static void onMouse(BLERemoteCharacteristic*, uint8_t* d, size_t l, bool){
  if(l<9) return;
  uint32_t seq=u32(d,0), now=millis();
  if(lastMArv&&now>lastMArv){float g=now-lastMArv; if(g<500)mLat[mLI++%LAT_N]=g;}
  lastMArv=now;
  if(mRx&&seq>mSeq+1) mLost+=seq-mSeq-1;
  mSeq=seq; mRx++; pktWin++;
}
static void onKbd(BLERemoteCharacteristic*, uint8_t* d, size_t l, bool){
  if(l<9) return;
  uint32_t seq=u32(d,0), now=millis();
  if(lastKArv&&now>lastKArv){float g=now-lastKArv; if(g<500)kLat[kLI++%LAT_N]=g;}
  lastKArv=now;
  if(kRx&&seq>kSeq+1) kLost+=seq-kSeq-1;
  kSeq=seq; kRx++; pktWin++;
}

// ── BLE Scan callback ────────────────────────────────────────────────────────
class ScanCB : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice dev) override {
    if(dev.getName()==PERIPHERAL_NAME){
      dev.getScan()->stop();
      pAddr=new BLEAddress(dev.getAddress());
      doConnect=true;
      Serial.printf("[SCAN] Found peripheral: %s\n",
                    dev.getAddress().toString().c_str());
    }
  }
};

// ── Connect ──────────────────────────────────────────────────────────────────
bool connectToPeripheral(){
  pClient=BLEDevice::createClient();
  if(!pClient->connect(*pAddr)){Serial.println("[BLE] Connect failed"); return false;}
  pClient->setMTU(517);
  pSvc=pClient->getService(SERVICE_UUID);
  if(!pSvc){pClient->disconnect(); return false;}
  pBuds =pSvc->getCharacteristic(CHAR_BUDS_UUID);
  pMouse=pSvc->getCharacteristic(CHAR_MOUSE_UUID);
  pKbd  =pSvc->getCharacteristic(CHAR_KBD_UUID);
  pCmd  =pSvc->getCharacteristic(CHAR_CMD_UUID);
  if(!pBuds||!pMouse||!pKbd||!pCmd){pClient->disconnect(); return false;}
  if(pBuds ->canNotify()) pBuds ->registerForNotify(onBuds);
  if(pMouse->canNotify()) pMouse->registerForNotify(onMouse);
  if(pKbd  ->canNotify()) pKbd  ->registerForNotify(onKbd);
  connected=true;
  modeStart=winStart=millis();
  Serial.println("[BLE] Connected and subscribed\n");
  return true;
}

// ── Print the loaded MATLAB policy on boot ───────────────────────────────────
void printPolicy(){
  Serial.println("==============================================");
  Serial.println("  MATLAB Q-TABLE DEPLOYED ON ESP32");
  Serial.println("==============================================");
  Serial.printf ("  States:  %d\n", Q_NUM_STATES);
  Serial.printf ("  Actions: %d\n", Q_NUM_ACTIONS);
  Serial.println("  Modes: DEPLOY | RL | BASELINE");
  Serial.println("  Send via Serial to switch: DEPLOY / RL / BASELINE");
  Serial.println("==============================================");
  Serial.println("\nLoaded optimal policy from MATLAB:");
  Serial.println("State | Buds(ms) | Mouse(ms) | Kbd(ms)  | Q-value");
  Serial.println("------+----------+-----------+----------+--------");
  for(int s=0;s<Q_NUM_STATES;s++){
    float b,m,k;
    decodeAction(OPTIMAL_POLICY[s],b,m,k);
    Serial.printf("  %2d  |   %5.1f  |    %5.1f  |   %5.1f  |  %.3f\n",
                  s, b, m, k, Q[s][OPTIMAL_POLICY[s]]);
  }
  Serial.println("\nCSV: CSV,<MODE>,<ms>,<avgLat>,<bLat>,<mLat>,<kLat>,<thr>,<loss>,<reward>,<action>,<eps>");
  Serial.println("==============================================\n");
}

// ── Serial command handler ────────────────────────────────────────────────────
void handleSerial(){
  if(!Serial.available()) return;
  String cmd=Serial.readStringUntil('\n'); cmd.trim(); cmd.toUpperCase();
  if(cmd=="DEPLOY"){
    mode=MODE_DEPLOY; autoSwitch=false;
    Serial.println(">>> DEPLOY mode — pure MATLAB greedy policy");
  } else if(cmd=="RL"){
    mode=MODE_RL; autoSwitch=false;
    Serial.println(">>> RL mode — online learning from MATLAB init");
  } else if(cmd=="BASELINE"){
    mode=MODE_BASELINE; autoSwitch=false;
    applyIntervals(BL_BUDS,BL_MOUSE,BL_KBD);
    Serial.println(">>> BASELINE mode — fixed intervals");
  } else if(cmd=="AUTO:ON"){
    autoSwitch=true; modeStart=millis();
    Serial.println(">>> Auto-cycle ON: DEPLOY→BASELINE→DEPLOY...");
  } else if(cmd=="AUTO:OFF"){
    autoSwitch=false;
    Serial.println(">>> Auto-cycle OFF");
  } else if(cmd=="STATUS"){
    const char* mStr = mode==MODE_DEPLOY?"DEPLOY":mode==MODE_RL?"RL":"BASELINE";
    Serial.printf("Mode:%s | RSSI:%d | TP:%.0fpps | Loss:%.1f%% | eps:%.3f\n",
                  mStr, rssi, tpPPS, lossRate(), epsilon);
  }
}

// ── Auto mode switch ─────────────────────────────────────────────────────────
void checkAutoSwitch(){
  if(!autoSwitch||millis()-modeStart<MODE_DURATION_MS) return;
  modeStart=millis();
  if(mode==MODE_DEPLOY){
    mode=MODE_BASELINE;
    applyIntervals(BL_BUDS,BL_MOUSE,BL_KBD);
    Serial.println(">>> AUTO → BASELINE");
  } else {
    mode=MODE_DEPLOY;
    Serial.println(">>> AUTO → DEPLOY");
  }
}

// ── Main scheduler step ──────────────────────────────────────────────────────
void schedulerStep(){
  float bl = avgLat(bLat,bLI);
  float ml = avgLat(mLat,mLI);
  float kl = avgLat(kLat,kLI);
  float al = (bl>0&&ml>0&&kl>0) ? 0.5f*bl+0.3f*ml+0.2f*kl : bl+ml+kl;
  float loss = lossRate();
  float rew  = reward(al, tpPPS, loss);
  const char* modeStr;

  if(mode==MODE_DEPLOY){
    // ── Pure MATLAB policy: no updates, no exploration ─────────────────────
    int s = estimateState();
    int a = greedyAction(s);    // picks highest Q-value from MATLAB training
    curState=s; curAction=a;
    float b,m,k; decodeAction(a,b,m,k);
    applyIntervals(b,m,k);
    modeStr="DEPLOY";

  } else if(mode==MODE_RL){
    // ── Online Q-learning starting from MATLAB Q-values ────────────────────
    int next=estimateState();
    float maxQ=Q[next][0];
    for(int a=1;a<Q_NUM_ACTIONS;a++) if(Q[next][a]>maxQ) maxQ=Q[next][a];
    // Bellman update
    Q[curState][curAction]+=RL_ALPHA*(rew+RL_GAMMA*maxQ-Q[curState][curAction]);
    // Epsilon-greedy action selection
    curState=next;
    curAction=((float)random(1000)/1000.0f<epsilon)
              ? random(Q_NUM_ACTIONS)
              : greedyAction(curState);
    if(epsilon>RL_EPS_MIN) epsilon*=RL_EPS_DECAY;
    float b,m,k; decodeAction(curAction,b,m,k);
    applyIntervals(b,m,k);
    modeStr="RL";

  } else {
    // ── Baseline: fixed intervals, measure only ────────────────────────────
    modeStr="BASELINE";
  }

  // ── CSV log → Python dashboard ────────────────────────────────────────────
  snprintf(csv,sizeof(csv),
    "CSV,%s,%lu,%.2f,%.2f,%.2f,%.2f,%.1f,%.2f,%.4f,%d,%.4f",
    modeStr, millis(), al, bl, ml, kl,
    tpPPS, loss, rew, curAction, epsilon);
  Serial.println(csv);
}

// ── Setup ────────────────────────────────────────────────────────────────────
void setup(){
  Serial.begin(115200);
  delay(500);
  pinMode(LED_PIN,OUTPUT);

  // Copy MATLAB Q-table from flash into RAM (so it can be updated in RL mode)
  memcpy(Q, Q_TABLE_INIT, sizeof(Q_TABLE_INIT));

  printPolicy();

  BLEDevice::init("BLE_RL_Central");
  BLEDevice::setPower(ESP_PWR_LVL_P9);
  BLEScan* scan=BLEDevice::getScan();
  scan->setAdvertisedDeviceCallbacks(new ScanCB());
  scan->setActiveScan(true);
  scan->setInterval(100);
  scan->setWindow(99);
  scan->start(30,false);
  Serial.println("[SCAN] Scanning for peripheral...");
}

// ── Loop ─────────────────────────────────────────────────────────────────────
void loop(){
  handleSerial();

  if(doConnect){
    if(connectToPeripheral()){
      digitalWrite(LED_PIN,HIGH);
      // Apply initial MATLAB optimal policy
      float b,m,k;
      decodeAction(OPTIMAL_POLICY[estimateState()],b,m,k);
      applyIntervals(b,m,k);
    }
    doConnect=false;
  }

  if(!connected){
    digitalWrite(LED_PIN, millis()%400<200);  // blink while scanning
    return;
  }

  if(!pClient->isConnected()){
    connected=false;
    Serial.println("[BLE] Lost connection — rescanning");
    BLEDevice::getScan()->start(30,false);
    return;
  }

  uint32_t now=millis();

  // Update throughput window every second
  if(now-winStart>=1000){
    tpPPS=pktWin; pktWin=0; winStart=now;
    rssi=pClient->getRssi();
  }

  // Scheduler update
  static uint32_t lastStep=0;
  if(now-lastStep>=UPDATE_MS){
    schedulerStep();
    lastStep=now;
  }

  checkAutoSwitch();
}
