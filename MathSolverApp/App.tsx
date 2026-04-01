import React, { useState, useEffect, useRef } from 'react';
import {
  SafeAreaView,
  StyleSheet,
  Text,
  View,
  FlatList,
  TouchableOpacity,
  StatusBar,
  Alert,
} from 'react-native';
import { Plus, History, Calculator, X, Zap } from 'lucide-react-native';
import { Camera, useCameraDevice, useCameraPermission } from 'react-native-vision-camera';
import { MainPipeline, FinalResult } from './src/services/MainPipeline';
import { Logger } from './src/services/Logger';

// --- APP COMPONENT ---

interface MathResult extends FinalResult {
  id: string;
  date: string;
}

const App = () => {
  const [history, setHistory] = useState<MathResult[]>([
    { id: '1', expression: '2 + 2 * 10', answer: '22', rawText: '2 + 2 * 10', date: '07/03/2026' },
  ]);

  const [isCameraActive, setIsCameraActive] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('back');
  const camera = useRef<Camera>(null);

  useEffect(() => {
    Logger.debug('App Initialized');
    if (!hasPermission) {
      requestPermission();
    }
  }, [hasPermission]);

  const handleCapture = async () => {
    if (!camera.current) return;
    
    setIsProcessing(true);
    Logger.trace('UI', 'Capture triggered');

    try {
      const photo = await camera.current.takePhoto({
        flash: 'off',
      });
      
      Logger.debug('Photo Captured', { path: photo.path });
      
      const result = await MainPipeline.processImage(`file://${photo.path}`);
      
      const newEntry: MathResult = {
        ...result,
        id: Date.now().toString(),
        date: new Date().toLocaleDateString(),
      };

      setHistory(prev => [newEntry, ...prev]);
      setIsCameraActive(false);
      
      Alert.alert('Equation Solved!', `${result.equation} = ${result.answer}`);
    } catch (error) {
      Logger.error('Pipeline Error', error);
      Alert.alert('Error', 'Failed to solve equation. Check logs.');
    } finally {
      setIsProcessing(false);
    }
  };

  const renderHistoryItem = ({ item }: { item: MathResult }) => (
    <View style={styles.card}>
      <Text style={styles.cardTitle}>{item.expression}</Text>
      <Text style={styles.cardResult}>= {item.answer}</Text>
      <View style={styles.cardFooter}>
        <History size={14} color="#888" />
        <Text style={styles.cardDate}>{item.date}</Text>
      </View>
    </View>
  );

  if (isCameraActive && device) {
    return (
      <View style={styles.cameraContainer}>
        <Camera
          ref={camera}
          style={StyleSheet.absoluteFill}
          device={device}
          isActive={true}
          photo={true}
        />
        
        {/* Camera Overlay */}
        <SafeAreaView style={styles.cameraOverlay}>
          <TouchableOpacity 
            style={styles.closeButton}
            onPress={() => setIsCameraActive(false)}
          >
            <X color="#FFF" size={30} />
          </TouchableOpacity>

          <View style={styles.cameraGuide}>
            <Text style={styles.guideText}>Center your equation</Text>
          </View>

          <TouchableOpacity 
            style={styles.captureButton}
            onPress={handleCapture}
            disabled={isProcessing}
          >
            <View style={styles.captureInner}>
              {isProcessing ? <Zap color="#000" size={30} /> : <Camera color="#000" size={30} />}
            </View>
          </TouchableOpacity>
        </SafeAreaView>
      </View>
    );
  }

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" />
      
      {/* Header */}
      <View style={styles.header}>
        <Text style={styles.headerTitle}>Math Solver</Text>
        <Text style={styles.headerSubtitle}>{history.length} solved equations</Text>
      </View>

      {/* Categories */}
      <View style={styles.categories}>
        <View style={[styles.categoryPill, styles.activePill]}>
          <Text style={styles.activePillText}>History</Text>
        </View>
      </View>

      {/* History Grid */}
      <FlatList
        data={history}
        renderItem={renderHistoryItem}
        keyExtractor={(item) => item.id}
        numColumns={2}
        contentContainerStyle={styles.listContent}
      />

      {/* FAB */}
      <TouchableOpacity 
        style={styles.fab}
        onPress={() => setIsCameraActive(true)}
      >
        <Plus color="#000" size={32} />
      </TouchableOpacity>

      {/* Bottom Nav */}
      <View style={styles.bottomNav}>
        <TouchableOpacity style={styles.navItem}>
          <Calculator size={24} color="#F7CE46" />
        </TouchableOpacity>
        <TouchableOpacity style={styles.navItem}>
          <History size={24} color="#888" />
        </TouchableOpacity>
      </View>
    </SafeAreaView>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000' },
  header: { padding: 20, marginTop: 10 },
  headerTitle: { fontSize: 34, fontWeight: 'bold', color: '#FFF' },
  headerSubtitle: { fontSize: 16, color: '#888', marginTop: 5 },
  categories: { flexDirection: 'row', paddingHorizontal: 20, marginBottom: 20 },
  categoryPill: { paddingHorizontal: 15, paddingVertical: 8, borderRadius: 20, backgroundColor: '#222' },
  activePill: { backgroundColor: '#333' },
  activePillText: { color: '#FFF', fontWeight: '500' },
  listContent: { paddingHorizontal: 15 },
  card: { flex: 1, backgroundColor: '#1C1C1E', borderRadius: 15, margin: 5, padding: 15, height: 160, justifyContent: 'space-between' },
  cardTitle: { fontSize: 18, fontWeight: '600', color: '#FFF' },
  cardResult: { fontSize: 22, color: '#F7CE46', fontWeight: 'bold', marginTop: 5 },
  cardFooter: { flexDirection: 'row', alignItems: 'center', marginTop: 10 },
  cardDate: { fontSize: 12, color: '#666', marginLeft: 5 },
  fab: { position: 'absolute', right: 20, bottom: 40, width: 65, height: 65, borderRadius: 32.5, backgroundColor: '#F7CE46', justifyContent: 'center', alignItems: 'center', elevation: 5 },
  bottomNav: { height: 60, backgroundColor: '#000', flexDirection: 'row', justifyContent: 'space-around', alignItems: 'center', borderTopWidth: 0.5, borderTopColor: '#222' },
  navItem: { padding: 10 },
  cameraContainer: { flex: 1, backgroundColor: '#000' },
  cameraOverlay: { flex: 1, justifyContent: 'space-between', alignItems: 'center', paddingVertical: 40 },
  closeButton: { alignSelf: 'flex-start', marginLeft: 20, padding: 10 },
  cameraGuide: { backgroundColor: 'rgba(0,0,0,0.5)', padding: 15, borderRadius: 20 },
  guideText: { color: '#FFF', fontSize: 16 },
  captureButton: { width: 80, height: 80, borderRadius: 40, backgroundColor: 'rgba(255,255,255,0.3)', justifyContent: 'center', alignItems: 'center' },
  captureInner: { width: 65, height: 65, borderRadius: 32.5, backgroundColor: '#F7CE46', justifyContent: 'center', alignItems: 'center' },
});

export default App;
