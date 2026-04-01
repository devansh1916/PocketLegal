import React, { useState, useEffect } from 'react';
import {
  SafeAreaView,
  StyleSheet,
  Text,
  View,
  FlatList,
  TouchableOpacity,
  StatusBar,
  Alert,
  ActivityIndicator,
} from 'react-native';
import { Plus, History, Calculator, Trash2, CheckCircle2 } from 'lucide-react-native';
import MathCanvas, { Stroke } from './src/components/MathCanvas';
import { InkService } from './src/services/InkService';
import { LlmService } from './src/services/LlmService';
import { SolverService } from './src/services/SolverService';
import { Logger } from './src/services/Logger';

// --- APP COMPONENT ---

interface MathResult {
  id: string;
  expression: string;
  answer: string;
  date: string;
}

const App = () => {
  const [history, setHistory] = useState<MathResult[]>([
    { id: '1', expression: '2 + 2 * 10', answer: '22', date: '07/03/2026' },
  ]);

  const [isWritingActive, setIsWritingActive] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentResult, setCurrentResult] = useState<string | null>(null);

  useEffect(() => {
    Logger.debug('Handwritten Math App Initialized');
  }, []);

  const handleSolve = async (strokes: Stroke[]) => {
    if (strokes.length === 0) return;
    
    setIsProcessing(true);
    Logger.trace('UI', 'Solving handwriting...');

    try {
      // 1. Digital Ink -> Text
      const rawText = await InkService.recognizeStrokes(strokes);
      
      // 2. Text -> Clean Equation (LLM)
      const equation = await LlmService.parseEquation(rawText);
      
      // 3. Equation -> Answer (mathjs)
      const answer = SolverService.calculate(equation);
      
      setCurrentResult(answer);
      
      const newEntry: MathResult = {
        id: Date.now().toString(),
        expression: equation,
        answer: answer,
        date: new Date().toLocaleDateString(),
      };

      setHistory(prev => [newEntry, ...prev]);
      Logger.debug('Handwriting Solved', { equation, answer });
    } catch (error) {
      Logger.error('Handwriting Solver Error', error);
      Alert.alert('Error', 'Failed to recognize math. Try again.');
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

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" />
      
      <View style={styles.header}>
        <Text style={styles.headerTitle}>Math Notes</Text>
        <Text style={styles.headerSubtitle}>{history.length} solved equations</Text>
      </View>

      {/* Special Writing Area */}
      <View style={styles.writingAreaContainer}>
        <View style={styles.areaHeader}>
          <Text style={styles.areaTitle}>Smart Whiteboard Area</Text>
          {isProcessing && <ActivityIndicator color="#F7CE46" size="small" />}
          {currentResult && !isProcessing && (
            <View style={styles.resultBadge}>
              <CheckCircle2 color="#F7CE46" size={16} />
              <Text style={styles.resultText}>Answer: {currentResult}</Text>
            </View>
          )}
        </View>
        
        <View style={styles.canvasWrapper}>
          <MathCanvas onStrokeComplete={handleSolve} />
        </View>

        <View style={styles.areaFooter}>
          <Text style={styles.footerHint}>Write your equation above to solve</Text>
          <TouchableOpacity onPress={() => setCurrentResult(null)}>
            <Trash2 color="#888" size={20} />
          </TouchableOpacity>
        </View>
      </View>

      {/* History Grid */}
      <View style={styles.historySection}>
        <Text style={styles.sectionTitle}>History</Text>
        <FlatList
          data={history}
          renderItem={renderHistoryItem}
          keyExtractor={(item) => item.id}
          numColumns={2}
          contentContainerStyle={styles.listContent}
        />
      </View>

      {/* FAB - Quick Note */}
      <TouchableOpacity 
        style={styles.fab}
        onPress={() => Alert.alert('New Note', 'Creating a blank math note...')}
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
  writingAreaContainer: {
    margin: 20,
    backgroundColor: '#1C1C1E',
    borderRadius: 20,
    padding: 15,
    height: 300,
    borderWidth: 1,
    borderColor: '#333',
  },
  areaHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 },
  areaTitle: { color: '#888', fontSize: 12, fontWeight: '700', textTransform: 'uppercase' },
  canvasWrapper: { flex: 1, borderRadius: 10, overflow: 'hidden' },
  areaFooter: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', marginTop: 10 },
  footerHint: { color: '#444', fontSize: 12, fontStyle: 'italic' },
  resultBadge: { flexDirection: 'row', alignItems: 'center', backgroundColor: 'rgba(247, 206, 70, 0.1)', paddingHorizontal: 10, paddingVertical: 4, borderRadius: 10 },
  resultText: { color: '#F7CE46', fontWeight: 'bold', fontSize: 14, marginLeft: 5 },
  historySection: { flex: 1, paddingHorizontal: 15 },
  sectionTitle: { color: '#FFF', fontSize: 20, fontWeight: 'bold', marginBottom: 15, paddingHorizontal: 5 },
  listContent: { paddingBottom: 100 },
  card: { flex: 0.5, backgroundColor: '#1C1C1E', borderRadius: 15, margin: 5, padding: 15, height: 140, justifyContent: 'space-between' },
  cardTitle: { fontSize: 16, fontWeight: '600', color: '#FFF' },
  cardResult: { fontSize: 20, color: '#F7CE46', fontWeight: 'bold' },
  cardFooter: { flexDirection: 'row', alignItems: 'center' },
  cardDate: { fontSize: 11, color: '#444', marginLeft: 5 },
  fab: { position: 'absolute', right: 20, bottom: 40, width: 65, height: 65, borderRadius: 32.5, backgroundColor: '#F7CE46', justifyContent: 'center', alignItems: 'center', elevation: 5, zIndex: 10 },
  bottomNav: { height: 60, backgroundColor: '#000', flexDirection: 'row', justifyContent: 'space-around', alignItems: 'center', borderTopWidth: 0.5, borderTopColor: '#222' },
  navItem: { padding: 10 },
});

export default App;
