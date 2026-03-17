"""
HEALTH DATA API ROUTES
Auth removed — called only from trusted MERN Express backend
"""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from datetime import datetime
from typing import List, Dict, Any
import logging
import json

from database.config import get_db
from database.models import HealthRecord
from database.crud import (
    create_health_record,
    get_health_record,
    get_user_health_records,
    get_latest_health_record,
    update_health_record_analysis
)
from schemas.health_schema import (
    HealthInput,
    HealthRecordResponse,
    HealthDataSubmitResponse
)
from Agents.reportanalyzer import ReportAnalyzerAgent
from Agents.masterhealth import MasterHealthAgent

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/health",
    tags=["Health Data"]
)

analyzer_agent = ReportAnalyzerAgent()
master_agent = MasterHealthAgent()

DEFAULT_USER_ID = 1  # No auth — all records stored under user 1


def _build_analysis_summary(analysis: Dict[str, Any]) -> str:
    if analysis.get("final_assessment"):
        final_assessment = analysis.get("final_assessment", {})
        risk_level = analysis.get("risk_level") or final_assessment.get("risk_level", "Unknown")
        score = final_assessment.get("score")
        alert = analysis.get("alert")
        summary = [f"Final risk level: {risk_level}"]
        if score is not None:
            summary.append(f"score={score}")
        if alert is not None:
            summary.append("alert triggered" if alert else "no alert triggered")
        return " | ".join(summary)
    return analyzer_agent.get_summary(analysis)


@router.post("/health-data", response_model=HealthDataSubmitResponse)
async def submit_health_data(
    data: HealthInput,
    db: Session = Depends(get_db)
):
    try:
        logger.info("Health data submission received")

        record = create_health_record(db, DEFAULT_USER_ID, data)

        health_data_dict = {
            "hba1c": data.hba1c,
            "glucose": data.glucose,
            "bmi": data.bmi,
            "age": data.age,
            "symptoms": data.symptoms,
        }

        workflow_result = master_agent.process_health_data(
            health_data=health_data_dict,
            manual_text=data.manual_text,
        )

        update_health_record_analysis(db, record.id, json.dumps(workflow_result))


        logger.info(f"Health record created: ID={record.id}")

        return HealthDataSubmitResponse(
            status="success",
            message="Health data processed through master health workflow",
            record_id=record.id,
            timestamp=datetime.utcnow(),
            workflow_status=workflow_result.get("workflow_status"),
            risk_level=workflow_result.get("risk_level"),
            alert=workflow_result.get("alert"),
            report=workflow_result.get("report"),
            final_assessment=workflow_result.get("final_assessment"),
        )

    except Exception as e:
        logger.error(f"Error submitting health data: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process health data: {str(e)}"
        )


@router.get("/health-data/{record_id}", response_model=HealthRecordResponse)
async def get_health_data(
    record_id: int,
    db: Session = Depends(get_db)
):
    try:
        record = get_health_record(db, record_id)  # ← fixed: use record_id not hardcoded 1

        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Health record not found"
            )

        return record

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving health record: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve health record"
        )


@router.get("/health-data", response_model=List[HealthRecordResponse])
async def get_user_health_data(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    try:
        records = get_user_health_records(db, DEFAULT_USER_ID, skip, limit)
        logger.info(f"Retrieved {len(records)} health records")
        return records

    except Exception as e:
        logger.error(f"Error retrieving health records: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve health records"
        )


@router.get("/health-data/{record_id}/analysis")
async def get_health_data_analysis(
    record_id: int,
    db: Session = Depends(get_db)
):
    try:
        record = get_health_record(db, record_id)  # ← fixed: use record_id

        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Health record not found"
            )

        if not record.analyzed or not record.analysis_result:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis not available for this record"
            )

        analysis = json.loads(record.analysis_result)
        analysis["summary"] = _build_analysis_summary(analysis)

        return {
            "record_id": record_id,
            "created_at": record.created_at,
            "analysis": analysis
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving analysis: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve analysis"
        )


@router.get("/latest")
async def get_latest_record(
    db: Session = Depends(get_db)
):
    try:
        record = get_latest_health_record(db, DEFAULT_USER_ID)

        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No health records found"
            )

        response = {
            "record": {
                "id": record.id,
                "hba1c": record.hba1c,
                "glucose": record.glucose,
                "bmi": record.bmi,
                "age": record.age,
                "created_at": record.created_at
            }
        }

        if record.analyzed and record.analysis_result:
            analysis = json.loads(record.analysis_result)
            response["analysis"] = analysis
            response["summary"] = _build_analysis_summary(analysis)

        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving latest record: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve latest record"
        )


@router.post("/analyze/{record_id}")
async def reanalyze_record(
    record_id: int,
    db: Session = Depends(get_db)
):
    try:
        record = get_health_record(db, record_id)  # ← fixed: use record_id

        if not record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Health record not found"
            )

        health_data_dict = {
            "hba1c": record.hba1c,
            "glucose": record.glucose,
            "bmi": record.bmi,
            "age": record.age
        }

        workflow_result = master_agent.process_health_data(health_data_dict)
        update_health_record_analysis(db, record.id, json.dumps(workflow_result))

        logger.info(f"Record {record_id} re-analyzed successfully")

        return {
            "status": "success",
            "message": "Record re-analyzed through master health workflow",
            "record_id": record_id,
            "workflow_status": workflow_result.get("workflow_status"),
            "risk_level": workflow_result.get("risk_level"),
            "alert": workflow_result.get("alert"),
            "report": workflow_result.get("report"),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error re-analyzing record: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to re-analyze record"
        )